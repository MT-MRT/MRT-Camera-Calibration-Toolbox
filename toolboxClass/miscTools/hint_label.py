# Loading a hint label with mouseoverevent as seen in:
# https://www.python-forum.de/viewtopic.php?t=18687 user wuf
# modified by Sebastian Schramm

import tkinter as tk


class MyHintLabel(tk.Toplevel):
    AUTO_CLEAR_TIME = 6000  # ms
    POPUP_TIME = 1000  # ms

    def __init__(self, message,
                 auto_clear=False, wait_popup=True):
        """Init hint."""
        self.message = message
        self.auto_clear = auto_clear
        self.wait_popup = wait_popup

        self.TIP_X_OFFSET = 10
        self.TIP_Y_OFFSET = 10

        # waiting calls of functions, cancelled when the hint is destroyed
        self.timers = []

        self.load_hint()
        if self.wait_popup:
            self.timers.append(self.after(self.POPUP_TIME, self.show_hint))
        else:
            self.show_hint()

        if self.auto_clear:
            self.timers.append(self.after(self.AUTO_CLEAR_TIME,
                                          self.clear_hint))

    def load_hint(self):
        """Load hint."""
        tk.Toplevel.__init__(self)
        self.overrideredirect(True)
        self.message_label = tk.Label(self, compound='left', text=self.message,
                                      bg='#EFEFFF', fg='#9A1046')

        self.message_label.pack()
        # not hidden with -alpha, it is ignored before the window is shown
        self.withdraw()

    def show_hint(self):
        """Show hint."""
        self.xpos = self.winfo_pointerx()  # get actual cursor position
        self.ypos = self.winfo_pointery()
        self.geometry('+%d+%d' % (self.xpos+self.TIP_X_OFFSET,
                                  self.ypos+self.TIP_Y_OFFSET))
        self.deiconify()
        self.update_idletasks()
        self.attributes("-alpha", 0.85)

    def destroy(self):
        """Cancel waiting calls, also when the main window is closed."""
        for timer in self.timers:
            self.after_cancel(timer)
        self.timers = []
        super().destroy()

    def clear_hint(self):
        """Destroy hint."""
        self.destroy()
