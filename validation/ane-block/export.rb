# Core ML wire fields from apple/coremltools mlmodel/format/{Model,FeatureTypes,NeuralNetwork}.proto.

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

def feature(name, shape)
  array = field(1, shape) + field(2, 65568)
  field(1, name) + field(3, field(5, array))
end

def layer(inputs, op, params = ''.b, name = nil)
  @index += 1
  name = name && name != "y" ? @prefix + name : name || "l#{@index}"
  info = field(1, name) + field(2, inputs) + field(3, name)
  @network << field(1, info << field(op, params))
  name
end

def weight(name, count)
  raw = File.binread(name + '.npy')
  raise name unless raw.start_with?("\x93NUMPY\x01".b)
  pos = 10 + raw[8, 2].unpack1('v')
  header = raw[10...pos]
  bytes = raw[pos..-1]
  size = header.include?("'<f2'") ? 2 : 4
  raise name unless header.include?("'<f#{size}'") && bytes.size == count * size
  field(size == 2 ? 2 : 1, bytes)
end

def conv(x, name, cin, cout, kernel = 1, groups = 1)
  p = field(1, cout) + field(2, cin) + field(10, groups) + field(20, [1, kernel])
  p << field(30, [1, 1]) << field(40, [1, 1]) << field(50, '')
  layer(x, 100, p << field(90, weight(name, cin * cout * kernel)), name)
end

def norm(x, name, output = nil)
  # Reduce across channels independently for each time step.
  axes = field(1, 1) + field(2, 1)
  delta = layer([x, layer(x, 1280, axes)], 905)
  variance = layer(layer([delta, delta], 231), 1280, axes)
  inv = layer(variance, 220, field(1, 1) + varint(29) + [1e-5].pack('e'))
  p = field(1, 1024) + field(2, weight(name + '.weight', 1024)) + field(3, 1)
  p << field(4, 1024) << field(5, weight(name + '.bias', 1024))
  layer(layer([delta, inv], 900), 245, p, output || name)
end

def silu(x)
  layer([x, layer(x, 130, field(40, ''))], 231)
end

def scale(x, alpha)
  layer(x, 231, varint(13) + [alpha].pack('e'))
end

def ff(x, i)
  p = "feed_forward#{i}"
  a = conv(norm(x, "norm_#{p}"), p + '.linear1.weight', 1024, 4096)
  b = conv(silu(a), p + '.linear2.weight', 4096, 1024)
  layer([x, scale(b, 0.5)], 230)
end

def slice(x, axis, first, stop, name = nil)
  layer(x, 350, field(1, first) + field(2, stop) + field(3, 1) + field(4, axis), name)
end

def constant(name, shape)
  layer([], 1070, field(1, shape) + field(2, weight(name, shape.inject(:*))))
end

Dir.chdir(ARGV.fetch(0))
# With --stack each graph connects six distinct encoder blocks.
stack = ARGV.include?('--stack')
count = stack ? 6 : 1
(stack ? 4 : 1).times do |group|
  @index = 0
  @network = field(5, 1)
  frame = [1, 1024, 1, 2]
  kv = [1, 8, 56, 128]
  desc = field(1, feature('x', frame)) + field(1, feature('mask', [1, 1, 1, 58]))
  desc << field(10, feature('y', frame))
  x = 'x'
  count.times do |j|
    @prefix = stack ? "b#{j}_" : ''
    Dir.chdir(stack ? (group * count + j).to_s : '.') do
      [kv, kv, [1, 1024, 1, 8]].each_with_index do |shape, i|
        desc << field(1, feature(@prefix + "past#{i}", shape)) << field(10, feature(@prefix + "next#{i}", shape))
      end

      x = ff(x, 1)
      packed = conv(norm(x, 'norm_self_att'), 'self_attn.qkv.weight', 1024, 3072)
      q, k, v = 3.times.map do |i|
        part = slice(packed, 0, i * 1024, (i + 1) * 1024)
        heads = layer(part, 1140, field(1, [1, 8, 128, 2]))
        layer(heads, 985, field(1, [0, 1, 3, 2]))
      end
      k, v = [k, v].each_with_index.map do |part, i|
        joined = layer([@prefix + "past#{i}", part], 980, field(1, 2))
        slice(joined, 1, 2, 58, "next#{i}")
        joined
      end
      u, w = %w[u v].map { |s| layer([q, constant("self_attn.bias_#{s}", [1, 8, 1, 128])], 880) }
      bd = layer([w, constant('relative', [1, 8, 128, 115])], 1045)
      # Shift the first query one column relative to the second.
      rows = [1, 0].each_with_index.map { |j, i| slice(slice(bd, 1, i, i + 1), 2, j, j + 58) }
      scores = layer([layer([u, k], 1045, field(2, 1)), layer(rows, 980, field(1, 2))], 230)
      masked = layer([scale(scores, 1 / Math.sqrt(128)), 'mask'], 880)
      context = layer([layer(masked, 950, field(1, 3)), v], 1045)
      merged = layer(layer(context, 985, field(1, [0, 1, 3, 2])), 1140, field(1, frame))
      x = layer([x, conv(merged, 'self_attn.o_proj.weight', 1024, 1024)], 230)

      z = conv(norm(x, 'norm_conv'), 'conv.pointwise_conv1_weight', 1024, 2048)
      gate = layer(slice(z, 0, 1024, 2048), 130, field(40, ''))
      b = layer([@prefix + 'past2', layer([slice(z, 0, 0, 1024), gate], 231)], 980, field(1, 3))
      slice(b, 2, 2, 10, 'next2')
      z = conv(b, 'conv.depthwise_conv_weight', 1, 1024, 9, 1024)
      x = layer([x, conv(silu(norm(z, 'conv.norm')), 'conv.pointwise_conv2_weight', 1024, 1024)], 230)
      x = norm(ff(x, 2), 'norm_out', j == count - 1 ? 'y' : nil)
    end
  end
  file = stack ? "stack#{group}.mlmodel" : 'block.mlmodel'
  File.binwrite(file, field(1, 4) + field(2, desc) + field(500, @network))
end
