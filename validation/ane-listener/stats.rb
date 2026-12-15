require 'csv'
ARGV.each do |file|
  rows = CSV.read(file, headers: true, converters: :numeric)
  elapsed = rows['frame_ms']
  backlog = rows['backlog_ms']
  pairs = rows.select { |r| r['frame'].even? }.map { |r| r['listener_ms'] }
  # In WAV mode frame_ms starts on receipt of the encoded row. Include the
  # age since the scheduled arrival to measure total input-to-completion.
  age = elapsed.zip(rows['queue_age_ms']).map { |t, wait| t + wait }
  puts File.basename(file)
  printf "mean %.2f p95 %.2f peak backlog %.1f final %.1f listener/pair %.2f mean completion age %.2f ms\n",
         elapsed.sum / rows.size, elapsed.sort[(rows.size * 0.95).ceil - 1],
         backlog.max, backlog.last, pairs.sum / pairs.size, age.sum / rows.size
end
