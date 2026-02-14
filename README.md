# CSL7110 - Machine Learning With Big Data: Assignment 1

**MapReduce and Apache Spark**

## Project Structure

```
.
├── mapreduce/
│   ├── WordCount.java              # Q4-Q6: Basic MapReduce WordCount
│   └── WordCountWithTimer.java     # Q9: WordCount with execution time & configurable splits
├── spark/
│   └── run_all_spark.py            # Q10-Q12: Combined PySpark script
├── data/
│   └── D184MB/                     # Project Gutenberg dataset (425 books)
└── README.md
```

## Dataset

The dataset contains **425 Project Gutenberg books** in plain text format (~184 MB total), stored under `data/D184MB/`.

## MapReduce (Hadoop)

### Q4-Q6: WordCount (`WordCount.java`)

Standard Hadoop MapReduce WordCount implementation:
- **Mapper** — Tokenizes each line, removes punctuation, emits `(word, 1)` pairs
- **Reducer** — Aggregates counts per word
- Uses a combiner for local aggregation

**Compile and run:**
```bash
hadoop com.sun.tools.javac.Main WordCount.java
jar cf WordCount.jar WordCount*.class
hadoop jar WordCount.jar WordCount <input_path> <output_path>
```

### Q9: WordCount with Timer (`WordCountWithTimer.java`)

Extended version with execution time measurement and configurable input split size to observe the effect on number of mappers and performance.

**Run with different split sizes:**
```bash
hadoop jar WordCountWithTimer.jar <input> <output>                  # default split
hadoop jar WordCountWithTimer.jar <input> <output> 1048576          # 1 MB splits
hadoop jar WordCountWithTimer.jar <input> <output> 10485760         # 10 MB splits
hadoop jar WordCountWithTimer.jar <input> <output> 67108864         # 64 MB splits
hadoop jar WordCountWithTimer.jar <input> <output> 134217728        # 128 MB splits
```

## Apache Spark (PySpark)

All Spark questions are combined in a single script: `spark/run_all_spark.py`

### Q10: Book Metadata Extraction and Analysis

- Extracts metadata (title, author, release date, language, encoding) from Gutenberg book headers using regex
- Analyzes books released per year, most common language, and average title length

### Q11: TF-IDF and Book Similarity

- Cleans text by removing Gutenberg headers/footers
- Tokenizes, lowercases, removes punctuation and stop words
- Computes TF-IDF scores for each book
- Calculates cosine similarity between book pairs
- Reports top 5 most similar books to a target and top 10 most similar pairs overall

### Q12: Author Influence Network

- Builds an influence network based on author publication timelines
- Authors publishing within X=5 years of each other form directed edges (earlier → later)
- Computes in-degree (most influenced) and out-degree (most influential) rankings

**Run the Spark script:**
```bash
spark-submit spark/run_all_spark.py
```

## Prerequisites

- **Hadoop** 3.3.x with Java 11
- **Apache Spark** 3.x with PySpark
- Python packages: `pyspark`

## Author

Harshal | IIT Jodhpur
