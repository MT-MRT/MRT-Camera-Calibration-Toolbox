"""Compile the translations (base.po) to the files used by gettext (base.mo).

Run this script after every change of a base.po file:

    python3 toolboxClass/locales/compile_translations.py
"""
import ast
import glob
import os
import struct

LOCALES = os.path.dirname(os.path.abspath(__file__))


def read_po(path):
    """Return the translations {msgid: msgstr} of a po file."""
    messages = {}
    msgid = None
    with open(path, encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            keyword, _, text = line.partition(' ')
            if keyword == 'msgid':
                msgid, in_id = ast.literal_eval(text), True
            elif keyword == 'msgstr':
                if msgid in messages:
                    raise ValueError('%s:%d: duplicate text' % (path, number))
                messages[msgid], in_id = ast.literal_eval(text), False
            elif line[0] in '\'"' and msgid is not None:
                if in_id:
                    msgid += ast.literal_eval(line)
                else:
                    messages[msgid] += ast.literal_eval(line)
            else:
                raise ValueError('%s:%d: not supported' % (path, number))
    return messages


def create_mo(messages):
    """Return the content of the mo file for the given translations."""
    # sorted by the original text, texts without translation are left out
    items = sorted((k.encode('utf-8'), v.encode('utf-8'))
                   for k, v in messages.items() if v)
    n = len(items)
    header_size = 7 * 4
    offset = header_size + 2 * n * 8
    tables, data = [], b''
    for texts in zip(*items):
        for text in texts:
            tables += [len(text), offset + len(data)]
            data += text + b'\0'
    # magic number, version, number of texts, position of both tables,
    # size and position of the (unused) hash table
    header = [0x950412de, 0, n, header_size, header_size + n * 8, 0, offset]
    return struct.pack('<%dI' % (7 + 4 * n), *header, *tables) + data


def main():
    for path in sorted(glob.glob(
            os.path.join(LOCALES, '*', 'LC_MESSAGES', '*.po'))):
        messages = read_po(path)
        with open(os.path.splitext(path)[0] + '.mo', 'wb') as f:
            f.write(create_mo(messages))
        print('%s: %d texts' % (os.path.relpath(path), len(messages) - 1))


if __name__ == '__main__':
    main()
