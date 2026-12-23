"""Check that the translations are complete and compiled."""
import ast
import glob
import gettext
import io
import os
import re

import pytest
from toolboxClass._Language import LOCALES
from toolboxClass.locales.compile_translations import create_mo, read_po

LANGUAGES = ['de', 'en']


def po_file(language):
    return os.path.join(LOCALES, language, 'LC_MESSAGES', 'base.po')


def used_texts():
    """Return all texts passed to self._() or translate() in the source."""
    texts = {}
    for path in glob.glob(os.path.join(os.path.dirname(LOCALES), '*.py')):
        with open(path, encoding='utf-8') as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and (
                    getattr(node.func, 'attr', None) == '_'
                    or getattr(node.func, 'id', None) == 'translate'):
                # only constant texts can be found and translated
                assert isinstance(node.args[0], ast.Constant), \
                    '%s:%d' % (path, node.lineno)
                texts[node.args[0].value] = '%s:%d' % (
                    os.path.basename(path), node.lineno)
    return texts


def test_create_mo():
    messages = {'': 'Content-Type: text/plain; charset=UTF-8\n',
                'b': 'zwei\n', 'a': '\u2b07 eins', 'empty': ''}
    t = gettext.GNUTranslations(io.BytesIO(create_mo(messages)))
    assert [t.gettext(s) for s in ('a', 'b', 'empty', 'c')] \
        == ['\u2b07 eins', 'zwei\n', 'empty', 'c']


@pytest.mark.xfail(strict=True, reason='texts are missing')
@pytest.mark.parametrize('language', LANGUAGES)
def test_all_texts_are_translated(language):
    messages = read_po(po_file(language))
    missing = {t: p for t, p in used_texts().items() if not messages.get(t)}
    assert not missing


@pytest.mark.xfail(strict=True, reason='po files contain duplicates')
@pytest.mark.parametrize('language', LANGUAGES)
def test_placeholders_are_kept(language):
    pattern = re.compile(r'%[.\d]*[a-z]|{\d*}')
    for text, translation in read_po(po_file(language)).items():
        if text:
            assert pattern.findall(text) == pattern.findall(translation)
            # keep line breaks at the start and end
            for i in (0, -1):
                assert (text[i] == '\n') == (translation[i] == '\n'), text


@pytest.mark.xfail(strict=True, reason='mo files are outdated')
@pytest.mark.parametrize('language', LANGUAGES)
def test_mo_files_are_up_to_date(language):
    path = po_file(language)
    with open(os.path.splitext(path)[0] + '.mo', 'rb') as f:
        assert f.read() == create_mo(read_po(path)), \
            'run toolboxClass/locales/compile_translations.py'
