import gettext
import os

# independent of the folder in which the toolbox is started
LOCALES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'locales')


class Mixin:
    def _(self, origin=u'missing'):
        aim = self.gt(origin)
        return aim

    def set_language(self):
        if self.language == 'en':
            el = gettext.translation('base',
                                     localedir=LOCALES,
                                     languages=['en'])
        elif self.language == 'de':
            el = gettext.translation('base',
                                     localedir=LOCALES,
                                     languages=['de'])
        el.install()
        self.gt = el.gettext
