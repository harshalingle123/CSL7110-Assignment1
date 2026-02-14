"""
Combined PySpark script for Questions 10, 11, and 12.
Loads data via Python to avoid Windows wholeTextFiles socket issues.
"""

import os
import sys
import glob as glob_module

# Environment setup
os.environ["JAVA_HOME"] = r"C:\Program Files\Microsoft\jdk-11.0.30.7-hotspot"
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PYSPARK_PYTHON"] = r"C:\Users\Harshal\.conda\envs\spark_env\python.exe"
os.environ["PYSPARK_DRIVER_PYTHON"] = r"C:\Users\Harshal\.conda\envs\spark_env\python.exe"
os.environ["PATH"] = os.environ["JAVA_HOME"] + r"\bin;" + r"C:\hadoop\bin;" + os.environ.get("PATH", "")

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    regexp_extract, col, length, avg, count, trim, explode, split,
    lower, regexp_replace, log, lit, sqrt as spark_sqrt, sum as spark_sum,
    udf, coalesce, min as spark_min, max as spark_max
)
from pyspark.sql.types import ArrayType, StringType, StructType, StructField
from pyspark.sql import functions as F

# Initialize Spark session
spark = SparkSession.builder \
    .appName("CSL7110 Assignment - Spark Questions") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.shuffle.partitions", "8") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# ============================================================
# Load data via Python (bypasses wholeTextFiles socket issues)
# ============================================================
DATA_DIR = r"E:\IITJ Material\Trimester-6\Machine Learning With Big Data\Assignment\data\D184MB"

print("Loading books from disk...")
book_data = []
for filepath in sorted(glob_module.glob(os.path.join(DATA_DIR, "*.txt"))):
    fname = os.path.basename(filepath)
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        book_data.append((fname, text))
    except Exception as e:
        print(f"  Warning: Could not read {fname}: {e}")

print(f"Loaded {len(book_data)} books from disk")

schema = StructType([
    StructField("file_name", StringType(), True),
    StructField("text", StringType(), True)
])
books_df = spark.createDataFrame(book_data, schema=schema)
books_df.cache()
total_books = books_df.count()

# ==================================================================
print("=" * 70)
print("QUESTION 10: Book Metadata Extraction and Analysis")
print("=" * 70)

print(f"\nTotal books loaded: {total_books}")
books_df.printSchema()

# Metadata Extraction
metadata_df = books_df.withColumn(
    "title",
    trim(regexp_extract(col("text"), r"(?i)Title:\s*(.+?)(?:\r?\n)", 1))
).withColumn(
    "release_date_str",
    trim(regexp_extract(col("text"),
        r"(?i)Release\s+Date:\s*([A-Za-z]+[\s,]+\d{0,2}[\s,]*\d{4})", 1))
).withColumn(
    "release_year",
    regexp_extract(
        regexp_extract(col("text"),
            r"(?i)Release\s+Date:\s*([A-Za-z]+[\s,]+\d{0,2}[\s,]*\d{4})", 1),
        r"(\d{4})", 1).cast("int")
).withColumn(
    "language",
    trim(regexp_extract(col("text"), r"(?i)Language:\s*(.+?)(?:\r?\n)", 1))
).withColumn(
    "encoding",
    trim(regexp_extract(col("text"),
        r"(?i)Character\s+set\s+encoding:\s*(.+?)(?:\r?\n)", 1))
).withColumn(
    "author",
    trim(regexp_extract(col("text"), r"(?i)Author:\s*(.+?)(?:\r?\n)", 1))
)
metadata_df.cache()

print("\n--- Extracted Metadata (Sample) ---")
metadata_df.select("file_name", "title", "release_date_str", "release_year",
                   "language", "encoding").show(20, truncate=50)

# Analysis
print("\n--- Books Released Per Year ---")
books_per_year = metadata_df.filter(col("release_year").isNotNull() & (col("release_year") > 0)) \
    .groupBy("release_year").agg(count("*").alias("num_books")).orderBy("release_year")
books_per_year.show(50, truncate=False)

print("\n--- Most Common Language ---")
language_counts = metadata_df.filter(col("language") != "") \
    .groupBy("language").agg(count("*").alias("num_books")).orderBy(col("num_books").desc())
language_counts.show(10, truncate=False)
most_common = language_counts.first()
if most_common:
    print(f"Most common language: {most_common['language']} ({most_common['num_books']} books)")

print("\n--- Average Title Length ---")
metadata_df.filter(col("title") != "").withColumn("title_length", length(col("title"))) \
    .agg(avg("title_length").alias("avg_title_length")).show()

print("\n--- Q10 Summary ---")
print(f"Total books:          {total_books}")
print(f"Titles extracted:     {metadata_df.filter(col('title') != '').count()}/{total_books}")
print(f"Dates extracted:      {metadata_df.filter(col('release_year') > 0).count()}/{total_books}")
print(f"Languages extracted:  {metadata_df.filter(col('language') != '').count()}/{total_books}")
print(f"Encodings extracted:  {metadata_df.filter(col('encoding') != '').count()}/{total_books}")

# ==================================================================
print("\n" + "=" * 70)
print("QUESTION 12: Author Influence Network")
print("=" * 70)

valid_books = metadata_df.filter(
    (col("author") != "") & col("release_year").isNotNull() & (col("release_year") > 0)
).select("file_name", "author", "release_year").distinct()

print(f"\nBooks with valid author and release year: {valid_books.count()}")
print("\nSample data:")
valid_books.show(20, truncate=40)

author_years = valid_books.groupBy("author") \
    .agg(spark_min("release_year").alias("earliest_year"),
         spark_max("release_year").alias("latest_year"),
         count("*").alias("num_books"))

print("\n--- Authors and Their Publication Spans ---")
author_years.orderBy("earliest_year").show(20, truncate=40)

X = 5
a1 = author_years.alias("a1")
a2 = author_years.alias("a2")
influence_edges = a1.join(a2,
    (col("a1.author") != col("a2.author")) &
    (col("a1.earliest_year") < col("a2.earliest_year")) &
    ((col("a2.earliest_year") - col("a1.earliest_year")) <= X)
).select(
    col("a1.author").alias("author1"), col("a2.author").alias("author2"),
    col("a1.earliest_year").alias("year1"), col("a2.earliest_year").alias("year2")
)

print(f"\n--- Influence Network (X = {X} years) ---")
print(f"Total influence edges: {influence_edges.count()}")
print("\nSample edges:")
influence_edges.show(20, truncate=40)

out_degree = influence_edges.groupBy(col("author1").alias("author")) \
    .agg(count("*").alias("out_degree")).orderBy(col("out_degree").desc())
in_degree = influence_edges.groupBy(col("author2").alias("author")) \
    .agg(count("*").alias("in_degree")).orderBy(col("in_degree").desc())

print("\n--- Top 5 Authors by OUT-DEGREE (Most Influential) ---")
out_degree.show(5, truncate=False)

print("\n--- Top 5 Authors by IN-DEGREE (Most Influenced) ---")
in_degree.show(5, truncate=False)

full_degree = out_degree.alias("o").join(in_degree.alias("i"),
    col("o.author") == col("i.author"), "outer"
).select(
    coalesce(col("o.author"), col("i.author")).alias("author"),
    coalesce(col("o.out_degree"), lit(0)).alias("out_degree"),
    coalesce(col("i.in_degree"), lit(0)).alias("in_degree")
).withColumn("total_degree", col("out_degree") + col("in_degree")).orderBy(col("total_degree").desc())

print("\n--- Full Degree Summary (Top 10) ---")
full_degree.show(10, truncate=False)

# ==================================================================
print("\n" + "=" * 70)
print("QUESTION 11: TF-IDF and Book Similarity")
print("=" * 70)

# Preprocessing: clean Gutenberg headers/footers in Python before creating DF
import re

def clean_gutenberg(text):
    upper = text.upper()
    for marker in ["*** START OF THIS PROJECT GUTENBERG EBOOK",
                   "*** START OF THE PROJECT GUTENBERG EBOOK"]:
        idx = upper.find(marker.upper())
        if idx != -1:
            nl = text.find("\n", idx)
            text = text[nl+1:] if nl != -1 else text[idx+len(marker):]
            break
    upper = text.upper()
    for marker in ["*** END OF THIS PROJECT GUTENBERG EBOOK",
                   "*** END OF THE PROJECT GUTENBERG EBOOK",
                   "END OF THE PROJECT GUTENBERG", "END OF PROJECT GUTENBERG"]:
        idx = upper.find(marker.upper())
        if idx != -1:
            text = text[:idx]
            break
    return text

# Build cleaned books data
clean_book_data = [(fname, clean_gutenberg(txt)) for fname, txt in book_data]
clean_schema = StructType([
    StructField("file_name", StringType(), True),
    StructField("clean_text", StringType(), True)
])
tfidf_df = spark.createDataFrame(clean_book_data, schema=clean_schema)

# Lowercase and remove punctuation
tfidf_df = tfidf_df.withColumn("clean_text", lower(col("clean_text")))
tfidf_df = tfidf_df.withColumn("clean_text", regexp_replace(col("clean_text"), r"[^a-z\s]", ""))
tfidf_df = tfidf_df.withColumn("clean_text", trim(regexp_replace(col("clean_text"), r"\s+", " ")))

# Tokenize
tfidf_df = tfidf_df.withColumn("words", split(col("clean_text"), " "))

# Remove stop words using Spark MLlib
from pyspark.ml.feature import StopWordsRemover
remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
tfidf_df = remover.transform(tfidf_df)

# Filter short words using SQL (no UDF)
tfidf_df = tfidf_df.withColumn(
    "filtered_words",
    F.expr("filter(filtered_words, x -> length(x) > 2)")
)

print("Preprocessing complete.")

# Collect filtered words into Python for TF-IDF computation
# (avoids PySpark worker socket issues on Windows)
import math
from collections import defaultdict, Counter

print("Computing TF-IDF in Python...")
book_words_rows = tfidf_df.select("file_name", "filtered_words").collect()
book_word_lists = {row["file_name"]: row["filtered_words"] for row in book_words_rows}

# Compute TF
book_tf = {}
for fname, words in book_word_lists.items():
    wc = Counter(words)
    total = len(words)
    book_tf[fname] = {w: c / total for w, c in wc.items()}

# Compute IDF
doc_freq_dict = defaultdict(int)
for fname, words in book_word_lists.items():
    for w in set(words):
        doc_freq_dict[w] += 1

N = len(book_word_lists)
idf_dict = {w: math.log(N / df) for w, df in doc_freq_dict.items()}

# Compute TF-IDF
book_vectors = defaultdict(dict)
for fname, tf_map in book_tf.items():
    for w, tf_val in tf_map.items():
        tfidf_val = tf_val * idf_dict.get(w, 0)
        if tfidf_val > 0:
            book_vectors[fname][w] = tfidf_val

print("TF-IDF calculation complete.")

# Show top TF-IDF scores
print("\nSample TF-IDF scores (highest):")
all_scores = []
for fname, wdict in book_vectors.items():
    for w, score in wdict.items():
        all_scores.append((fname, w, book_tf[fname][w], idf_dict[w], score))
all_scores.sort(key=lambda x: x[4], reverse=True)
top_scores = spark.createDataFrame(all_scores[:20], ["file_name", "word", "tf", "idf", "tfidf"])
top_scores.show(20, truncate=False)

# Cosine similarity
print("\nComputing cosine similarity...")
book_names = sorted(book_vectors.keys())

def cosine_sim_dicts(d1, d2):
    common_words = set(d1.keys()) & set(d2.keys())
    if not common_words:
        return 0.0
    dot = sum(d1[w] * d2[w] for w in common_words)
    norm1 = math.sqrt(sum(v**2 for v in d1.values()))
    norm2 = math.sqrt(sum(v**2 for v in d2.values()))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)

# Find top 5 similar to "10.txt"
TARGET_BOOK = "10.txt"
target_vec = book_vectors.get(TARGET_BOOK, {})
similarities = []
for name in book_names:
    if name != TARGET_BOOK:
        sim = cosine_sim_dicts(target_vec, book_vectors[name])
        similarities.append((name, sim))

similarities.sort(key=lambda x: x[1], reverse=True)

print(f"\n--- Top 5 Most Similar Books to '{TARGET_BOOK}' ---")
sim_df = spark.createDataFrame(similarities[:5], ["other_book", "cosine_similarity"])
sim_df.show(truncate=False)

# Top 10 most similar pairs
print("\n--- Top 10 Most Similar Book Pairs Overall ---")
all_pairs = []
for i in range(len(book_names)):
    for j in range(i + 1, len(book_names)):
        sim = cosine_sim_dicts(book_vectors[book_names[i]], book_vectors[book_names[j]])
        all_pairs.append((book_names[i], book_names[j], sim))

all_pairs.sort(key=lambda x: x[2], reverse=True)
pairs_df = spark.createDataFrame(all_pairs[:10], ["book_a", "book_b", "cosine_similarity"])
pairs_df.show(truncate=False)

print("\n" + "=" * 70)
print("ALL SPARK QUESTIONS COMPLETED SUCCESSFULLY")
print("=" * 70)

spark.stop()
