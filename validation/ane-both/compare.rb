# Both files are mono 24 kHz signed 16-bit WAVs written by speech.
def pcm(path)
  b = File.binread(path)
  raise path unless b[36, 4] == 'data' && b[22, 2].unpack1('v') == 1 &&
                    b[24, 4].unpack1('V') == 24_000 && b[34, 2].unpack1('v') == 16
  b[44, b[40, 4].unpack1('V')].unpack('s<*')
end

reference, candidate = ARGV.map { |p| pcm(p) }
raise 'question reply length mismatch' unless reference.size == candidate.size && !reference.empty?
error = reference.zip(candidate).map { |x, y| (x - y).abs }
power = reference.sum { |x| x * x }
noise = error.sum { |x| x * x }
printf "%d samples, peak difference %.6f, signal/error %.2f dB\n",
       reference.size, error.max / 32768.0, 10 * Math.log10(power.to_f / noise)
