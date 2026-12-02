"""Memory-safe pipeline for the complete Goodreads dataset."""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data.preprocessing import clean_text, prepare_interactions
from models.classifier import ContentBasedRecommender
from models.evaluator import evaluate_recommender


def iter_gzip_json(path: Path) -> Iterable[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if line:
                yield json.loads(line)


def discover_categories(data_dir: Path) -> list[str]:
    categories = []
    for path in sorted(data_dir.glob("goodreads_books_*.json.gz")):
        category = path.name[len("goodreads_books_") : -len(".json.gz")]
        categories.append(category)
    return categories


def load_books_to_sqlite(connection: sqlite3.Connection, data_dir: Path, categories: list[str]) -> int:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS books (
            book_id TEXT PRIMARY KEY,
            title TEXT,
            description TEXT,
            publisher TEXT,
            language_code TEXT,
            authors TEXT,
            popular_shelves TEXT,
            category TEXT,
            content TEXT
        )
        """
    )
    connection.execute("DELETE FROM books")
    insert_sql = """
        INSERT OR IGNORE INTO books (
            book_id, title, description, publisher, language_code,
            authors, popular_shelves, category, content
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    total = 0

    for category in categories:
        path = data_dir / "goodreads_books_{}.json.gz".format(category)
        batch = []
        for record in iter_gzip_json(path):
            book_id = str(record.get("book_id", "")).strip()
            if not book_id:
                continue

            title = str(record.get("title", "") or "")
            description = str(record.get("description", "") or "")
            publisher = str(record.get("publisher", "") or "")
            language_code = str(record.get("language_code", "") or "")
            authors = " ".join(
                str(author.get("author_id", "")) + " " + str(author.get("role", ""))
                for author in record.get("authors", [])
                if isinstance(author, dict)
            )
            shelves = " ".join(
                str(shelf.get("name", ""))
                for shelf in record.get("popular_shelves", [])
                if isinstance(shelf, dict)
            )
            content = clean_text(
                "{} {} {} {} {}".format(
                    title,
                    description,
                    authors,
                    shelves,
                    publisher,
                )
            )
            batch.append(
                (
                    book_id,
                    title,
                    description,
                    publisher,
                    language_code,
                    authors,
                    shelves,
                    category,
                    content,
                )
            )
            if len(batch) >= 5000:
                connection.executemany(insert_sql, batch)
                total += len(batch)
                batch.clear()

        if batch:
            connection.executemany(insert_sql, batch)
            total += len(batch)
        connection.commit()
        print("Kitaplar yüklendi: {} ({})".format(category, total), flush=True)

    return connection.execute("SELECT COUNT(*) FROM books").fetchone()[0]


def load_positive_interactions(
    connection: sqlite3.Connection,
    data_dir: Path,
    categories: list[str],
) -> tuple[int, int]:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS positive_interactions (
            user_id TEXT,
            book_id TEXT,
            rating INTEGER,
            PRIMARY KEY (user_id, book_id)
        ) WITHOUT ROWID
        """
    )
    connection.execute("DELETE FROM positive_interactions")
    insert_sql = """
        INSERT OR IGNORE INTO positive_interactions (user_id, book_id, rating)
        VALUES (?, ?, ?)
    """
    total_read = 0
    total_positive = 0

    for category in categories:
        path = data_dir / "goodreads_interactions_{}.json.gz".format(category)
        if not path.exists():
            continue

        batch = []
        category_read = 0
        started = time.time()
        for record in iter_gzip_json(path):
            category_read += 1
            total_read += 1
            try:
                rating = int(record.get("rating", 0))
            except (TypeError, ValueError):
                rating = 0
            if rating < 4:
                continue
            user_id = str(record.get("user_id", "")).strip()
            book_id = str(record.get("book_id", "")).strip()
            if not user_id or not book_id:
                continue
            batch.append((user_id, book_id, rating))
            total_positive += 1

            if len(batch) >= 10000:
                connection.executemany(insert_sql, batch)
                batch.clear()

            if category_read % 1000000 == 0:
                connection.commit()
                print(
                    "{}: {:,} satir okundu, toplam {:,}".format(
                        category,
                        category_read,
                        total_read,
                    ),
                    flush=True,
                )

        if batch:
            connection.executemany(insert_sql, batch)
        connection.commit()
        print(
            "{} tamamlandi: {:,} satir, {:.1f} dakika".format(
                category,
                category_read,
                (time.time() - started) / 60,
            ),
            flush=True,
        )

    return (
        total_read,
        connection.execute("SELECT COUNT(*) FROM positive_interactions").fetchone()[0],
    )


def build_filtered_dataset(
    connection: sqlite3.Connection,
    min_user_interactions: int,
    min_book_interactions: int,
) -> tuple[list[str], list[str]]:
    connection.execute("DROP TABLE IF EXISTS eligible_users")
    connection.execute("DROP TABLE IF EXISTS eligible_books")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS eligible_users AS
        SELECT user_id
        FROM positive_interactions
        GROUP BY user_id
        HAVING COUNT(*) >= ?
        """,
        (min_user_interactions,),
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS eligible_books AS
        SELECT p.book_id
        FROM positive_interactions p
        JOIN eligible_users u ON u.user_id = p.user_id
        GROUP BY p.book_id
        HAVING COUNT(*) >= ?
        """,
        (min_book_interactions,),
    )

    users = [
        row[0]
        for row in connection.execute(
            "SELECT user_id FROM eligible_users ORDER BY user_id"
        )
    ]
    books = [
        row[0]
        for row in connection.execute(
            """
            SELECT b.book_id
            FROM eligible_books e
            JOIN books b ON b.book_id = e.book_id
            ORDER BY b.book_id
            """
        )
    ]
    return users, books


def load_filtered_books(connection: sqlite3.Connection) -> pd.DataFrame:
    placeholders = ""
    rows = connection.execute(
        """
        SELECT b.book_id, b.title, b.description, b.publisher,
               b.language_code, b.authors, b.popular_shelves,
               b.category, b.content
        FROM eligible_books e
        JOIN books b ON b.book_id = e.book_id
        ORDER BY b.book_id
        """
    ).fetchall()
    columns = [
        "book_id",
        "title",
        "description",
        "publisher",
        "language_code",
        "authors",
        "popular_shelves",
        "category",
        "content",
    ]
    return pd.DataFrame(rows, columns=columns)


def load_filtered_interactions(
    connection: sqlite3.Connection,
    user_limit: int | None = None,
) -> pd.DataFrame:
    limit_sql = ""
    parameters: tuple = ()
    if user_limit is not None:
        limit_sql = " LIMIT ?"
        parameters = (user_limit,)
    rows = connection.execute(
        """
        SELECT p.user_id, p.book_id, p.rating
        FROM positive_interactions p
        JOIN eligible_users u ON u.user_id = p.user_id
        JOIN eligible_books b ON b.book_id = p.book_id
        """
        + limit_sql,
        parameters,
    ).fetchall()
    return pd.DataFrame(rows, columns=["user_id", "book_id", "rating"])


def load_evaluation_interactions(
    connection: sqlite3.Connection,
    evaluation_users: int,
) -> pd.DataFrame:
    connection.execute("DROP TABLE IF EXISTS evaluation_users")
    connection.execute(
        """
        CREATE TABLE evaluation_users AS
        SELECT user_id
        FROM eligible_users
        ORDER BY RANDOM()
        LIMIT ?
        """,
        (evaluation_users,),
    )
    rows = connection.execute(
        """
        SELECT p.user_id, p.book_id, p.rating
        FROM positive_interactions p
        JOIN evaluation_users e ON e.user_id = p.user_id
        JOIN eligible_books b ON b.book_id = p.book_id
        """
    ).fetchall()
    return pd.DataFrame(rows, columns=["user_id", "book_id", "rating"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Goodreads recommendation pipeline")
    parser.add_argument(
        "--data-dir",
        default=str(PROJECT_ROOT.parent / "veriler"),
    )
    parser.add_argument("--min-user-interactions", type=int, default=5)
    parser.add_argument("--min-book-interactions", type=int, default=5)
    parser.add_argument("--evaluation-users", type=int, default=2000)
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "artifacts"),
    )
    parser.add_argument(
        "--reuse-data",
        action="store_true",
        help="Use existing SQLite books and positive_interactions tables.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / "goodreads.sqlite"

    categories = discover_categories(data_dir)
    print("Kategoriler: {}".format(", ".join(categories)), flush=True)

    connection = sqlite3.connect(database_path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA temp_store=FILE")

    started = time.time()
    if args.reuse_data:
        book_count = connection.execute("SELECT COUNT(*) FROM books").fetchone()[0]
        unique_positive = connection.execute(
            "SELECT COUNT(*) FROM positive_interactions"
        ).fetchone()[0]
        rows_read = 209530114
    else:
        book_count = load_books_to_sqlite(connection, data_dir, categories)
        print("Toplam benzersiz kitap: {:,}".format(book_count), flush=True)
        rows_read, unique_positive = load_positive_interactions(
            connection,
            data_dir,
            categories,
        )
    print(
        "Etkileşimler okundu: {:,}; benzersiz pozitif: {:,}".format(
            rows_read,
            unique_positive,
        ),
        flush=True,
    )

    users, books = build_filtered_dataset(
        connection,
        args.min_user_interactions,
        args.min_book_interactions,
    )
    print(
        "Uygun kullanıcı: {:,}; uygun kitap: {:,}".format(
            len(users),
            len(books),
        ),
        flush=True,
    )
    if not users or not books:
        raise RuntimeError("Filtreler sonucu uygun veri bulunamadi.")

    filtered_books = load_filtered_books(connection)
    recommender = ContentBasedRecommender(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
    ).fit(filtered_books)

    model_path = output_dir / "recommendation_model.joblib"
    joblib.dump(
        {
            "recommender": recommender,
            "categories": categories,
            "min_user_interactions": args.min_user_interactions,
            "min_book_interactions": args.min_book_interactions,
        },
        model_path,
        compress=3,
    )
    filtered_books.to_pickle(output_dir / "filtered_books.pkl")

    evaluation_frame = load_evaluation_interactions(
        connection,
        args.evaluation_users,
    )
    evaluation_frame["is_read"] = True
    evaluation_frame["positive"] = True
    evaluation_users = sorted(evaluation_frame["user_id"].unique())
    if len(evaluation_users) > args.evaluation_users:
        evaluation_users = evaluation_users[
            :: max(1, len(evaluation_users) // args.evaluation_users)
        ][: args.evaluation_users]
    evaluation_frame = evaluation_frame[
        evaluation_frame["user_id"].isin(evaluation_users)
    ].copy()

    train_rows = []
    test_rows = []
    for _, user_rows in evaluation_frame.groupby("user_id"):
        shuffled = user_rows.sample(
            frac=1.0,
            random_state=42 + len(train_rows),
        )
        test_size = max(1, int(round(len(shuffled) * 0.2)))
        test_size = min(test_size, len(shuffled) - 1)
        test_rows.append(shuffled.iloc[:test_size])
        train_rows.append(shuffled.iloc[test_size:])

    train = pd.concat(train_rows, ignore_index=True) if train_rows else evaluation_frame.iloc[0:0].copy()
    test = pd.concat(test_rows, ignore_index=True) if test_rows else evaluation_frame.iloc[0:0].copy()
    metrics = evaluate_recommender(
        recommender,
        train,
        test,
        k=5,
    )

    summary = {
        "categories": categories,
        "total_interactions_read": rows_read,
        "unique_positive_interactions": unique_positive,
        "unique_books": book_count,
        "eligible_users": len(users),
        "eligible_books": len(filtered_books),
        "evaluation": metrics,
        "elapsed_minutes": round((time.time() - started) / 60, 2),
    }
    pd.Series(summary).to_json(output_dir / "processing_summary.json", indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Model: {}".format(model_path), flush=True)
    print("Veritabani: {}".format(database_path), flush=True)
    connection.close()


if __name__ == "__main__":
    main()
