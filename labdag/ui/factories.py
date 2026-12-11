"""Default Qt factories for built-in wire types."""

import labdag as ld
from labdag.media.images import ImageType, make_image_preview
from labdag.media.video import ImageBufferType, VideoType, make_frame_preview
from labdag.mesh import CubeType, MeshType, SphereType, make_mesh_preview
from labdag.previews import make_record_preview
from labdag.signals import SignalType
from labdag.tables import TableType, make_table_preview
from labdag.ui.chart import make_line_preview, make_waveform_preview
from labdag.ui.editors import make_bool_editor, make_color_editor, make_path_editor

EDITORS = {
    ld.Bool: lambda _port, send: make_bool_editor(send),
    ld.Path: lambda _port, send: make_path_editor(send),
    ld.Color: lambda _port, send: make_color_editor(send),
}

PREVIEWS = {
    ld.Record: make_record_preview,
    ld.Array: make_line_preview,
    SignalType: make_waveform_preview,
    TableType: make_table_preview,
    ImageType: make_image_preview,
    VideoType: make_frame_preview,
    ImageBufferType: make_frame_preview,
    MeshType: make_mesh_preview,
    CubeType: make_mesh_preview,
    SphereType: make_mesh_preview,
}
