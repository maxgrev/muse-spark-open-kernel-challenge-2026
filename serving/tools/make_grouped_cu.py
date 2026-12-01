"""Writes muse_spark_grouped_moe.cu for the serving patch from muse_decode_layer/pmoe_s1.py (the grouped NVFP4 expert kernels
of the kernel track), with the three lines over 380 characters wrapped (the patch rules allow 400 at most).

    python3 serving/tools/make_grouped_cu.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'muse_decode_layer' / 'pmoe_s1.py'
OUT = ROOT / 'serving' / 'sglang' / 'sglang' / 'python' / 'sglang' / 'srt' / 'layers' / 'muse_spark_grouped_moe.cu'
LIMIT = 380

text = SRC.read_text()
cu = re.search(r"_CUDA = r'''(.*?)'''\n\n_EXT = ", text, re.S).group(1)


def wrap_template(line):
    """asm volatile("...") template string: cut the literal after ', ' into adjacent literals."""
    head = line[: line.index('"')]
    body = line[line.index('"') + 1: line.rindex('"')]
    tail = line[line.rindex('"') + 1:]
    parts, cur = [], ''
    for tok in re.split(r'(?<=, )', body):
        if len(cur) + len(tok) > 150 and cur:
            parts.append(cur)
            cur = ''
        cur += tok
    parts.append(cur)
    pad = ' ' * (len(head))
    out = [head + '"' + parts[0] + '"']
    out += [pad + '"' + p + '"' for p in parts[1:-1]]
    if len(parts) > 1:
        out.append(pad + '"' + parts[-1] + '"' + tail)
    else:
        out[0] += tail
    return out


def wrap_operands(line):
    """operand list ': "+f"(d[0]), "+f"(d[1]), ...': eight operands per line."""
    indent = line[: len(line) - len(line.lstrip())]
    ops = re.findall(r'"\+f"\(d\[\d+\]\)', line)
    assert ops and line.lstrip().startswith(': "+f"'), line[:60]
    out = []
    for i in range(0, len(ops), 8):
        chunk = ', '.join(ops[i:i + 8])
        lead = ': ' if i == 0 else '  '
        out.append(indent + lead + chunk + (',' if i + 8 < len(ops) else ''))
    return out


lines = []
for line in cu.split('\n'):
    if len(line) <= LIMIT:
        lines.append(line)
    elif line.lstrip().startswith('asm volatile("'):
        lines += wrap_template(line)
    elif line.lstrip().startswith(': "+f"'):
        lines += wrap_operands(line)
    else:
        raise SystemExit('unexpected long line: ' + line[:80])

header = ('// Grouped NVFP4 expert kernels for Muse Spark on Hopper (BF16 activations, NVFP4 weights decoded in registers).\n'
          '// Built by muse_spark_grouped_moe.py; the wgmma operand lists are wrapped to keep every line under 400 characters.\n')
out = header + '\n'.join(lines)
bad = [(i + 1, len(l)) for i, l in enumerate(out.split('\n')) if len(l) > 399]
assert not bad, bad
OUT.write_text(out)
print('wrote', OUT, len(out), 'bytes,', out.count('\n') + 1, 'lines, longest', max(len(l) for l in out.split('\n')))
