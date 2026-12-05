"""Functions for text records, templates, regular expressions, and JSON."""

import json
import re

import labdag as ld
from labdag.graph import read_json


class Split(ld.Node):
    """Split text into a list at each literal separator. Adjacent separators keep empty fields.

    Clear the separator to split on runs of whitespace.
    """

    KIND = "labdag.split"
    text = ld.In(ld.Text, None)
    separator = ld.In(ld.Text, ",")
    out = ld.Out(ld.List)

    def update(self, ports):
        if self.text is not None:
            self.out = self.text.split(self.separator or None)


class Format(ld.Node):
    """Fill a text template once each argument row has a value.

    Use {} for each row in order, {0} to reuse the first row, or {0:.2f} for two decimal places.
    Double the braces to include literal braces.
    """

    KIND = "labdag.format"
    template = ld.In(ld.Text, "{}")
    args = ld.Stack(minimum=1, value=ld.In(ld.Any))
    out = ld.Out(ld.Text)

    def update(self, ports):
        args = [row.value for row in self.args]
        if all(value is not None for value in args):
            self.out = self.template.format(*args)


class Match(ld.Node):
    """Find the first regular expression match anywhere in the text.

    Send the matched text, its capture groups in order, and whether the pattern matched.
    A miss sends empty text, an empty list, and false.
    """

    KIND = "labdag.match"
    text = ld.In(ld.Text, None)
    pattern = ld.In(ld.Text, ".+")
    out = ld.Out(ld.Text)
    groups = ld.Out(ld.List)
    matched = ld.Out(ld.Bool)

    def update(self, ports):
        if self.text is not None:
            match = re.search(self.pattern, self.text)
            self.out = match.group() if match else ""
            self.groups = list(match.groups()) if match else []
            self.matched = match is not None


class ParseJSON(ld.Node):
    """Read any JSON value from text or a file. Fire reload to reread the file."""

    KIND = "labdag.parse_json"
    ABBREVIATION = "ParseJSON"
    text = ld.In(ld.Text, None, multiline=True)
    path = ld.FileInput()
    reload = ld.In(ld.Trigger)
    out = ld.Out(ld.Any)

    def hidden_ports(self):
        return {"text"} if self.path else {"reload"}

    def update(self, ports):
        if self.path:
            if not self.sent or ports & {"path", "reload"}:
                self.out = read_json(self.path)
        elif self.text is not None:
            self.out = json.loads(self.text)
        elif self.sent:
            self.out = None
