# Run after bootstrapping the 4B Listener and priming the silence cache.
require 'json'
require 'fileutils'
root = 'target/ane24'
out = 'target/PhoneListener'
FileUtils.mkdir_p(out)
File.open("#{root}/silence-v1.safetensors", 'rb') do |f|
  header = JSON.parse(f.read(f.read(8).unpack1('Q<')))
  start = f.pos
  read = lambda do |key|
    lo, hi = header.fetch(key).fetch('data_offsets')
    f.seek(start + lo)
    f.read(hi - lo)
  end
  abort 'Unexpected Listener alignment' unless read.call('alignment').unpack('l<*') == [76, 2657]
  filters = File.binread('../fvoice-models/AmphionLive-1.0-4B-MLX-4bit/encoder/mel_filters.npy')
  abort 'Unexpected mel filters' unless filters.include?('(128, 257)') && filters.include?('<f4')
  File.open("#{out}/front.bin", 'wb') do |io|
    io.write(filters[-128*257*4..])
    %w[conv_in layers.0.depthwise_conv layers.1.depthwise_conv layers.0.pointwise_conv layers.1.pointwise_conv linear].each do |layer|
      key = "subsampling.#{layer}"
      io.write(read.call("history.#{key}")) if header.key?("history.#{key}")
      %w[weight bias].each do |suffix|
        abort 'Expected F32' unless header.fetch("#{key}.#{suffix}")['dtype'] == 'F32'
        io.write(read.call("#{key}.#{suffix}"))
      end
    end
    io.write(read.call('seed'))
  end
end
4.times { |g| FileUtils.cp("#{root}/stack#{g}.mlmodel", out) }
