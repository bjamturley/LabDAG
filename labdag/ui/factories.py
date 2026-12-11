"""Default Qt factories for built-in wire types."""

import labdag as ld
from labdag.media.images import ImageType, image_preview
from labdag.media.video import ImageBufferType, VideoType, frame_preview
from labdag.mesh import CubeType, MeshType, SphereType, mesh_preview
from labdag.preview import record_preview
from labdag.signals import SignalType
from labdag.tables import TableType, table_preview
from labdag.ui.chart import line_preview, waveform_preview
from labdag.ui.widgets import bool_editor, color_editor, path_editor

EDITORS = {
    ld.Bool: lambda _port, send: bool_editor(send),
    ld.Path: lambda _port, send: path_editor(send),
    ld.Color: lambda _port, send: color_editor(send),
}

PREVIEWS = {
    ld.Record: record_preview,
    ld.Array: line_preview,
    SignalType: waveform_preview,
    TableType: table_preview,
    ImageType: image_preview,
    VideoType: frame_preview,
    ImageBufferType: frame_preview,
    MeshType: mesh_preview,
    CubeType: mesh_preview,
    SphereType: mesh_preview,
}
