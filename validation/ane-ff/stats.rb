# Input rows contain backend, module count, timing boundary, pass and ms.
lines = ARGF.each_line.select { |line| line =~ /^(ane|cpu|metal),/ }
lines.group_by { |line| line.split(',').take(3) }.each do |(backend,n,mode),rows|
  ms = rows.map { |row| row.split(',').last.to_f }.sort
  midpoint = ms.length / 2
  median = (ms[midpoint] + ms[(ms.length-1)/2]) * 0.5
  printf "%s %s %s n=%d median %.3f ms, %.3f ms/module, %.2f ms/48, mean %.3f ms\n",
         backend,n,mode,ms.length,median,median/n.to_i,median*48/n.to_i,ms.sum/ms.length
end
