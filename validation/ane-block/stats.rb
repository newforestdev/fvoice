ARGV.each do |path|
  lines = File.readlines(path)
  puts File.basename(path), lines.grep(/^stream /)
  groups = lines.grep(/^(metal|coreml),/).map { |l| l.split(',') }.group_by { |row| row[1] }
  groups.each do |key, rows|
    times = rows.map { |r| Float(r.last) }.sort
    n = times.size
    printf "%s n=%d mean=%.4f median=%.4f p95=%.4f ms\n", key, n, times.sum / n,
           (times[(n - 1) / 2] + times[n / 2]) / 2, times[(n * 0.95).ceil - 1]
  end
end
