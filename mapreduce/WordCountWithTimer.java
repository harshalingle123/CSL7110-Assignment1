import java.io.IOException;
import java.util.StringTokenizer;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

/**
 * Q9: WordCount with execution time measurement and configurable split size.
 *
 * Usage:
 *   hadoop jar WordCountWithTimer.jar <input_path> <output_path> [split_maxsize_bytes]
 *
 * Example runs to experiment with split sizes:
 *   hadoop jar WordCountWithTimer.jar 200.txt output1           (default split size)
 *   hadoop jar WordCountWithTimer.jar 200.txt output2 1048576   (1 MB splits)
 *   hadoop jar WordCountWithTimer.jar 200.txt output3 10485760  (10 MB splits)
 *   hadoop jar WordCountWithTimer.jar 200.txt output4 67108864  (64 MB splits)
 *   hadoop jar WordCountWithTimer.jar 200.txt output5 134217728 (128 MB splits)
 */
public class WordCountWithTimer {

    public static class Map extends Mapper<LongWritable, Text, Text, IntWritable> {

        private final static IntWritable one = new IntWritable(1);
        private Text word = new Text();

        @Override
        public void map(LongWritable key, Text value, Context context)
                throws IOException, InterruptedException {
            String line = value.toString().replaceAll("[^a-zA-Z0-9\\s]", "");
            StringTokenizer tokenizer = new StringTokenizer(line);
            while (tokenizer.hasMoreTokens()) {
                word.set(tokenizer.nextToken());
                context.write(word, one);
            }
        }
    }

    public static class Reduce extends Reducer<Text, IntWritable, Text, IntWritable> {

        private IntWritable result = new IntWritable();

        @Override
        public void reduce(Text key, Iterable<IntWritable> values, Context context)
                throws IOException, InterruptedException {
            int sum = 0;
            for (IntWritable val : values) {
                sum += val.get();
            }
            result.set(sum);
            context.write(key, result);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: WordCountWithTimer <input_path> <output_path> [split_maxsize_bytes]");
            System.exit(1);
        }

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "word count with timer");
        job.setJarByClass(WordCountWithTimer.class);

        // Q9: Set the split max size if provided as argument
        if (args.length >= 3) {
            long splitMaxSize = Long.parseLong(args[2]);
            job.getConfiguration().setLong(
                "mapreduce.input.fileinputformat.split.maxsize", splitMaxSize);
            System.out.println("Split max size set to: " + splitMaxSize + " bytes");
        } else {
            System.out.println("Using default split max size");
        }

        job.setMapperClass(Map.class);
        job.setCombinerClass(Reduce.class);
        job.setReducerClass(Reduce.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(IntWritable.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        FileOutputFormat.setOutputPath(job, new Path(args[1]));

        // Q9: Measure and display total execution time
        long startTime = System.currentTimeMillis();
        boolean success = job.waitForCompletion(true);
        long endTime = System.currentTimeMillis();

        long totalTimeMs = endTime - startTime;
        double totalTimeSec = totalTimeMs / 1000.0;

        System.out.println("===========================================");
        System.out.println("Job completed: " + (success ? "SUCCESS" : "FAILURE"));
        System.out.println("Total execution time: " + totalTimeMs + " ms (" + totalTimeSec + " seconds)");
        System.out.println("===========================================");

        System.exit(success ? 0 : 1);
    }
}
