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

def projection(input, output, file, cin, cout)
  raw = File.binread(file)
  raise file unless raw.start_with?("\x93NUMPY\x01".b)
  pos = 10 + raw[8, 2].unpack1("v")
  shape = raw[10...pos]
  raise shape unless shape.include?("'<f2'") && shape.include?("(#{cout}, #{cin},") && shape.include?("False")
  bytes = raw[pos..-1]
  raise file unless bytes.size == cin * cout * 2
  params = field(1, cout) + field(2, cin) + field(10, 1) + field(20, [1, 1])
  params << field(30, [1, 1]) << field(40, [1, 1]) << field(50, '')
  params << field(90, field(2, bytes))
  layer(input, 100, params, output)
end

Dir.chdir(ARGV.fetch(0)) do
  # The optional six-way graph isolates the cost of separate predictions.
  # Its inputs are captured independently, so it cannot replace a live block.
  groups = if ARGV.include?('--group')
             { 'group' => [0, 1, 22, 23, 46, 47] }
           else
             (0...48).map { |i| ["ff#{i}", [i]] }.to_h
           end
  groups.each do |name, indices|
    @network = field(5, 1)
    @index = 0
    desc = ''.b
    indices.each do |i|
      suffix = indices.size == 1 ? '' : i.to_s
      desc << field(1, feature("input#{suffix}", 1024, 2))
      desc << field(10, feature("output#{suffix}", 1024, 2))
      h = projection("input#{suffix}", "up#{suffix}", "w#{i}-1.npy", 1024, 4096)
      gate = layer(h, 130, field(40, ''))
      a = layer([gate, h], 231)
      projection(a, "output#{suffix}", "w#{i}-2.npy", 4096, 1024)
    end
    File.binwrite("#{name}.mlmodel", field(1, 4) + field(2, desc) + field(500, @network))
  end
end
