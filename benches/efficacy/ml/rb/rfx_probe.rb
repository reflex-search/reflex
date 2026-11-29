# The tests and callers keys of every Ruby candidate from one traced test run
# (MULTI_LANGUAGE_PLAN.md step 6e). ml_keys.py loads it with `ruby -r` before the tests:
#
#   RFX_ROOT     the work copy
#   RFX_TARGETS  one line per candidate: "i<TAB>file<TAB>line" (the line of its `def`)
#   RFX_MARKS    the marks, each written once:
#                "T<TAB>i<TAB>file:line<TAB>Class#test"  test `file:line` ran candidate i
#                "C<TAB>i<TAB>file:line<TAB>caller"      the line that called it, and the
#                                                        method around that line ("" at
#                                                        the top level or in a class body)
#
# A test is the minitest method running (`Minitest::Test#run`: its setup and teardown
# count), at the line of its `def` in the class that declares it. A `:call` event's
# `lineno` is the line of `def`. The call site is the caller's frame; a C frame between
# (`Array#each`, `public_send`) has the caller's line, so the caller is the first frame
# whose next frame is on another line.
require "minitest"

module RfxProbe
  ROOT = File.realpath(ENV.fetch("RFX_ROOT"))
  REAL = Hash.new { |h, p| h[p] = (File.realpath(p) rescue p) }
  TARGETS = {}
  File.foreach(ENV.fetch("RFX_TARGETS")) do |l|
    i, f, n = l.chomp.split("\t")
    TARGETS[[File.join(ROOT, f), Integer(n)]] = i
  end
  OUT = File.open(ENV.fetch("RFX_MARKS"), "w").tap { |f| f.sync = true }
  SEEN = {}

  def self.rel(path)
    p = REAL[path]
    p.start_with?(ROOT + "/") ? p[(ROOT.size + 1)..] : nil
  end

  def self.mark(line)
    return if SEEN[line]
    SEEN[line] = true
    OUT.write(line + "\n")
  end

  module CurrentTest
    def run
      loc = (self.class.instance_method(name).source_location rescue nil)
      where = loc && RfxProbe.rel(loc[0])
      $rfx_test = where && "#{where}:#{loc[1]}\t#{self.class.name}##{name}"
      super
    ensure
      $rfx_test = nil
    end
  end
  Minitest::Test.prepend(CurrentTest)

  TRACE = TracePoint.new(:call) do |t|
    i = TARGETS[[REAL[t.path], t.lineno]]
    next unless i
    if (cur = $rfx_test)
      RfxProbe.mark("T\t#{i}\t#{cur}")
    end
    frames = caller_locations(2, 12) || []
    site = frames.first
    next unless site && (path = RfxProbe.rel(site.path))
    j = 0
    j += 1 while frames[j + 1] && frames[j + 1].path == frames[j].path && frames[j + 1].lineno == frames[j].lineno
    label = frames[j].base_label.to_s
    RfxProbe.mark("C\t#{i}\t#{path}:#{site.lineno}\t#{label.start_with?("<") ? "" : label}")
  end
  TRACE.enable
end
