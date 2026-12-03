# Ruby definitions (MULTI_LANGUAGE_PLAN.md step 6e), for ml_keys.py. Ruby 3.4 (Prism):
#
#   ruby ml/rbkeys.rb defs ROOT DIR..   one JSON line per `def` in DIR: {file, name, recv,
#                                       owner, line, singleton, overrides}. `line` is the
#                                       line of `def`; `recv` the last name of the class or
#                                       module around (nil at the top level); `owner` its
#                                       full name; `singleton`: `def self.x` or inside
#                                       `class << self`; `overrides`: an ancestor in DIR (a
#                                       superclass, an included or prepended module; for a
#                                       singleton method the superclass and extended
#                                       modules) declares the name too.
#
# The tests and callers keys come from a traced test run (ml/rb/rfx_probe.rb).
require "prism"
require "json"

mode, root, *dirs = ARGV
abort "usage: rbkeys.rb defs ROOT DIR.." unless mode == "defs" && root && !dirs.empty?
root = File.realpath(root)

# Every class and module: full name -> {super:, includes:, extends:, nesting:, methods:}.
Mod = Struct.new(:supers, :includes, :extends, :nestings, :imethods, :smethods)
mods = Hash.new { |h, k| h[k] = Mod.new([], [], [], [], Hash.new(0), Hash.new(0)) }
rows = []

class Walk < Prism::Visitor
  def initialize(file, mods, rows)
    @file, @mods, @rows, @nest, @single = file, mods, rows, [], false
    super()
  end

  def full(name) = (@nest + [name]).join("::").delete_prefix("::")

  def scope(node, name)
    @nest.push(name.delete_prefix("::"))
    me = @nest.join("::")
    m = @mods[me]
    m.nestings << @nest.dup
    yield m
    node.body&.then { |b| collect_mixins(b, m) }
    super_single, @single = @single, false
    node.body && visit(node.body)
    @single = super_single
    @nest.pop
  end

  def collect_mixins(body, m)
    stmts = body.is_a?(Prism::StatementsNode) ? body.body : []
    stmts.each do |s|
      next unless s.is_a?(Prism::CallNode) && s.receiver.nil? && s.arguments
      target = { include: m.includes, prepend: m.includes, extend: m.extends }[s.name]
      next unless target
      s.arguments.arguments.each { |a| target << [a.slice, @nest.dup] if a.is_a?(Prism::ConstantReadNode) || a.is_a?(Prism::ConstantPathNode) }
    end
  end

  def visit_class_node(node)
    scope(node, node.constant_path.slice) { |m| m.supers << [node.superclass.slice, @nest.dup] if node.superclass }
  end

  def visit_module_node(node)
    scope(node, node.constant_path.slice) { |_| }
  end

  def visit_singleton_class_node(node)
    return super unless node.expression.is_a?(Prism::SelfNode)
    was, @single = @single, true
    node.body && visit(node.body)
    @single = was
  end

  def visit_def_node(node)
    single = @single || node.receiver.is_a?(Prism::SelfNode)
    owner = @nest.join("::")
    if !owner.empty?
      (single ? @mods[owner].smethods : @mods[owner].imethods)[node.name.to_s] += 1
    end
    @rows << { file: @file, name: node.name.to_s, recv: @nest.last&.split("::")&.last, owner: owner,
               line: node.location.start_line, singleton: single }
    # A def inside a def is not a method of the class around; skip its body.
  end
end

dirs.each do |dir|
  Dir.glob(File.join(root, dir, "**", "*.rb")).sort.each do |path|
    rel = path.delete_prefix(root + "/")
    res = Prism.parse_file(path)
    Walk.new(rel, mods, rows).visit(res.value)
  end
end

# A constant `name` written inside `nest`: the innermost enclosing scope that has it.
resolve = lambda do |name, nest|
  return name.delete_prefix("::") if name.start_with?("::") && mods.key?(name.delete_prefix("::"))
  nest.size.downto(0) do |i|
    c = (nest[0, i] + [name]).join("::")
    return c if mods.key?(c)
  end
  nil
end

# Does an ancestor of `owner` (not `owner` itself) declare `name`? A singleton method
# looks in the superclasses' singleton methods and the extended modules' methods.
overrides = lambda do |owner, name, single|
  seen, todo = {}, [[owner, single]]
  until todo.empty?
    o, s = todo.shift
    next if seen[[o, s]]
    seen[[o, s]] = true
    m = mods[o]
    return true if [o, s] != [owner, single] && (s ? m.smethods : m.imethods)[name] > 0
    m.supers.each { |x, n| (c = resolve.(x, n)) && todo << [c, s] }
    (s ? m.extends : m.includes).each { |x, n| (c = resolve.(x, n)) && todo << [c, false] }
  end
  false
end

rows.each do |r|
  r[:overrides] = !r[:owner].empty? && overrides.(r[:owner], r[:name], r[:singleton])
  puts JSON.generate(r)
end
