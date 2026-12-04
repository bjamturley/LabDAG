"""Nodes for primitive values."""

import labdag as ld


def holder(kind, *, drop_files=()):
    """Builds the node that holds a value of a type and sends it on."""

    def update(self, ports):
        self.out = self.value

    return type(
        kind.name,
        (ld.Node,),
        {
            "__doc__": f"Holds a value of type {kind.name} and sends it on.",
            "value": ld.In(kind, drop_files=drop_files),
            "out": ld.Out(kind, like="value"),
            "update": update,
        },
    )


Number, Text, Bool = map(holder, (ld.Number, ld.Text, ld.Bool))
Path = holder(ld.Path, drop_files=("*",))
