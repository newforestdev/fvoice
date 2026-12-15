# Offline, fixed-shape Core ML probe for the Qwen Base waveform tail.
# Wire fields follow apple/coremltools mlmodel/format/{Model,FeatureTypes,NeuralNetwork}.proto.
require 'json'

def varint(n)
  raise 'negative field' if n < 0
  bytes = ''.b
  while n >= 128
    bytes << ((n & 127) | 128)
    n >>= 7
  end
  bytes << n
end

def field(id, value)
  case value
  when Array then value.map { |item| field(id, item) }.join.b
  when Integer then varint(id * 8) << varint(value)
  else varint(id * 8 + 2) << varint(value.bytesize) << value.b
  end
end

def feature(name, channels, width)
  array = field(1, [1, channels, 1, width]) + field(2, 65568)
  field(1, name) + field(3, field(5, array))
end

def layer(inputs, op, params = ''.b, name = nil)
  @index += 1
  name ||= "l#{@index}"
  info = field(1, name) + field(2, inputs) + field(3, name)
  @network << field(1, info << field(op, params))
  name
end

def weights(name)
  entry = @header.fetch("decoder.decoder.#{name}")
  raise name unless entry['dtype'] == 'F32'
  start, stop = entry['data_offsets']
  @file.seek(@offset + start)
  @file.read(stop - start)
end

def snake(x, prefix)
  # x + sin(alpha*x)^2 / (beta+epsilon), with log-parameters on disk.
  a = weights("#{prefix}.alpha").unpack('e*').map { |v| Math.exp(v) }
  b = weights("#{prefix}.beta").unpack('e*').map { |v| 1.0 / (Math.exp(v) + 1e-9) }
  scale = lambda do |input, factors|
    layer(input, 245, field(1, [factors.size, 1, 1]) + field(2, field(1, factors.pack('e*'))))
  end
  sine = layer(scale.call(x, a), 710)
  layer([x, scale.call(layer([sine, sine], 231), b)], 230)
end

def slice(x, start, length, name = nil)
  layer(x, 350, field(1, start) + field(2, start + length) + field(3, 1) + field(4, 2), name)
end

def conv(x, prefix, dilation: 1, stride: 1)
  w = "#{prefix}.conv.weight"
  a, b, kernel = @header.fetch("decoder.decoder.#{w}")['shape']
  up = stride > 1
  cin, cout = up ? [a, b] : [b, a]
  keep = up ? 1 : (kernel - 1) * dilation
  raise prefix if up && kernel != 2 * stride
  if keep > 0
    past, future = "past#{@slot}", "next#{@slot}"
    @slot += 1
    @description << field(1, feature(past, cin, keep)) << field(10, feature(future, cin, keep))
    x = layer([past, x], 980, field(1, 3))
    slice(x, @width, keep, future)
  end
  if up && @polyphase
    # Repack [input, output, 2 * stride] into [output * stride, input, 2].
    # Each pair uses the previous sample first, just like the Metal path.
    raw = weights(w).unpack('L<*')
    packed = Array.new(raw.length)
    cin.times do |i|
      (cout * stride).times do |o|
        from = (i * cout + o / stride) * kernel + o % stride
        to = (o * cin + i) * 2
        packed[to] = raw[from + stride]
        packed[to+1] = raw[from]
      end
    end
    bias = weights("#{prefix}.conv.bias").unpack('e*').flat_map { |v| [v] * stride }
    params = field(1, cout * stride) + field(2, cin) + field(10, 1) + field(20, [1, 2])
    params << field(30, [1, 1]) << field(40, [1, 1]) << field(50, '') << field(70, 1)
    params << field(90, field(1, packed.pack('L<*'))) << field(91, field(1, bias.pack('e*')))
    y = layer(x, 100, params, "conv_#{prefix.tr('.', '_')}")
    y = layer(y, 1140, field(1, [1, cout, stride, @width]))
    y = layer(y, 985, field(1, [0, 1, 3, 2]))
    @width *= stride
    return layer(y, 1140, field(1, [1, cout, 1, @width]))
  end
  params = field(1, cout) + field(2, cin) + field(10, 1) + field(20, [1, kernel])
  params << field(30, [1, stride]) << field(40, [1, dilation]) << field(50, '')
  params << field(60, up ? 1 : 0) << field(70, 1)
  params << field(90, field(1, weights(w))) << field(91, field(1, weights("#{prefix}.conv.bias")))
  y = layer(x, 100, params, "conv_#{prefix.tr('.', '_')}")
  @width *= stride
  up ? slice(y, stride, @width) : y
end

@polyphase = ARGV.include?('--polyphase')
frames = Integer(ARGV.fetch(0))
raise 'expected 2 or 4 frames' unless [2, 4].include?(frames)
@file = File.open('models/qwen-base/speech_tokenizer/model.safetensors', 'rb')
@header = JSON.parse(@file.read(@file.read(8).unpack1('Q<')))
@offset = @file.pos
@slot = @index = 0
@width = frames * 4
@description = field(1, feature('input', 1024, @width))
@network = field(5, 1) # exact input ranks
x = conv('input', '0')
[8, 5, 4, 3].each_with_index do |stride, i|
  p = "#{i + 1}.block"
  x = conv(snake(x, "#{p}.0"), "#{p}.1", stride: stride)
  [1, 3, 9].each_with_index do |d, j|
    u = "#{p}.#{j + 2}"
    h = conv(snake(x, "#{u}.act1"), "#{u}.conv1", dilation: d)
    h = conv(snake(h, "#{u}.act2"), "#{u}.conv2")
    x = layer([x, h], 230)
  end
end
layer(conv(snake(x, '5'), '6'), 760, '', 'pcm')
raise 'unexpected decoder layout' unless @slot == 18 && @width == frames * 1920
@description << field(10, feature('pcm', 1, @width))
File.open(ARGV.fetch(1), 'wb') do |out|
  out << field(1, 4) << field(2, @description)
  out << varint(500 * 8 + 2) << varint(@network.bytesize) << @network
end
