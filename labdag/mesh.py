"""Cartesian 3D points, primitives, and indexed triangle meshes."""

import json
from dataclasses import dataclass, replace
from functools import cached_property
from math import dist, isfinite
from numbers import Real
from operator import attrgetter
from pathlib import Path

import numpy as np
import shapely

from labdag.geometry import Shape
from labdag.graph import DataType, In, List, Text

MESH_SUFFIXES = (".obj", ".stl", ".ply", ".off", ".glb", ".gltf")


def mesh_preview():
    """Builds an orbitable view of a mesh, a cube, or a sphere."""
    # That module builds its nodes on this one.
    from labdag.mesh_preview import MeshPreview

    view = MeshPreview()
    return view, lambda value: view.set_mesh(getattr(value, "mesh", value))


def read_mesh(path):
    """Reads triangle geometry from a local file in scene coordinates."""
    import trimesh

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in MESH_SUFFIXES:
        raise ValueError(f"Unsupported mesh format. Choose one of {', '.join(MESH_SUFFIXES)}.")
    # STL stores each triangle separately. Join its shared vertices on import.
    surface = trimesh.load_mesh(path, skip_materials=True, process=suffix == ".stl")
    if not len(surface.faces):
        raise ValueError("The file contains no mesh faces.")
    return Mesh(surface.vertices, surface.faces)


@dataclass(frozen=True)
class Point3D:
    x: float
    y: float
    z: float

    def __post_init__(self):
        if not all(
            isinstance(n, Real) and not isinstance(n, bool) and isfinite(n) for n in self.xyz
        ):
            raise ValueError("A 3D point requires three finite numbers.")

    @property
    def xyz(self):
        return (self.x, self.y, self.z)

    def __str__(self):
        return f"{self.x:g}, {self.y:g}, {self.z:g}"

    @classmethod
    def parse(cls, text):
        x, y, z = text.split(",")
        return cls(float(x), float(y), float(z))

    def distance(self, other):
        return dist(self.xyz, other.xyz)

    def center(self):
        return self


Point3DType = Point3D.wire_type = DataType(
    "Point3D",
    Point3D(0, 0, 0),
    "#6d86b5",
    parse=Point3D.parse,
    encode=lambda p: {"x": float(p.x), "y": float(p.y), "z": float(p.z)},
    decode=lambda data: Point3D(**data),
)
MeshType = DataType(
    "Mesh",
    color="#7976ad",
    preview=mesh_preview,
    encode=lambda m: {"vertices": m.vertices.tolist(), "faces": m.faces.tolist()},
    decode=lambda data: Mesh(**data),
    load_file=read_mesh,
    file_filter=f"Mesh files ({' '.join('*' + suffix for suffix in MESH_SUFFIXES)});;All files (*)",
)
CubeType = DataType(
    "Cube",
    color="#718ac4",
    preview=mesh_preview,
    casts={MeshType: attrgetter("mesh")},
    encode=lambda c: {"center": Point3DType.encode(c.center()), "side": float(c.side)},
    decode=lambda data: Cube(Point3DType.decode(data["center"]), data["side"]),
)
SphereType = DataType(
    "Sphere",
    color="#857bc0",
    preview=mesh_preview,
    casts={MeshType: attrgetter("mesh")},
    encode=lambda s: {
        "center": Point3DType.encode(s.center()),
        "radius": float(s.radius),
        "resolution": int(s.resolution),
    },
    decode=lambda data: Sphere(
        Point3DType.decode(data["center"]), data["radius"], data["resolution"]
    ),
)


def numeric_rows(values, label):
    if isinstance(values, str):
        values = json.loads(values)
    if isinstance(values, (tuple, list)):
        values = [row.xyz if isinstance(row, Point3D) else row for row in values]
    try:
        rows = np.asarray(values)
    except ValueError as error:
        raise ValueError(f"{label} requires rows of three numbers.") from error
    if rows.shape == (0,):
        rows = rows.reshape(0, 3)
    if rows.ndim != 2 or rows.shape[1] != 3 or rows.dtype.kind not in "iuf":
        raise ValueError(f"{label} requires rows of three numbers.")
    if not np.isfinite(rows).all():
        raise ValueError(f"{label} requires finite numbers.")
    return rows


class MeshRowsInput(In):
    """Accepts editable JSON rows and numeric rows from List or Array wires."""

    def __init__(self):
        kind = replace(
            Text | List,
            default=None,
            encode=lambda rows: rows if isinstance(rows, str) else json.dumps(rows.tolist()),
        )
        super().__init__(kind, "[]")

    def receive(self, value):
        if value is None:
            return None
        rows = numeric_rows(value, self.name.capitalize())
        return value if isinstance(value, str) else rows


@dataclass(frozen=True, eq=False)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    wire_type = MeshType

    def __post_init__(self):
        vertices = numeric_rows(self.vertices, "Vertices").astype(float)
        faces = numeric_rows(self.faces, "Faces")
        if faces.dtype.kind == "f" and not np.equal(faces, np.floor(faces)).all():
            raise ValueError("Face indexes must be whole numbers.")
        if (faces < 0).any() or (faces >= len(vertices)).any():
            raise ValueError("A face index falls outside the vertex list.")
        faces = faces.astype(np.intp)
        vertices.flags.writeable = faces.flags.writeable = False
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "faces", faces)
        if (self.face_areas == 0).any():
            raise ValueError("Each face needs three vertices that span a triangle.")

    def __str__(self):
        return f"{len(self.vertices)} vertices, {len(self.faces)} faces"

    @cached_property
    def edges(self):
        edges = self.faces[:, [(0, 1), (1, 2), (2, 0)]].reshape(-1, 2)
        return np.unique(np.sort(edges, axis=1), axis=0)

    @cached_property
    def face_areas(self):
        a, b, c = self.vertices[self.faces].transpose(1, 0, 2)
        return np.hypot.reduce(np.cross(b - a, c - a), axis=1) / 2

    def center(self):
        if not len(self.faces):
            return None
        centers = self.vertices[self.faces].mean(axis=1)
        centroid = np.average(centers, axis=0, weights=self.face_areas)
        return Point3D(*centroid)

    def project(self, plane):
        """Unites the projected face areas in the chosen plane's coordinate units."""
        axes = {"XY": (0, 1), "XZ": (0, 2), "YZ": (1, 2)}[plane]
        triangles = self.vertices[:, axes][self.faces]
        polygons = shapely.polygons(triangles)
        polygons = polygons[shapely.area(polygons) > 0]
        # Join adjacent faces on each side before overlapping the two silhouettes.
        front = shapely.is_ccw(shapely.get_exterior_ring(polygons))
        area = shapely.union(
            shapely.union_all(polygons[front]), shapely.union_all(polygons[~front])
        )
        return Shape.from_area(area)


def positive_length(value, name):
    if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite, positive number.")


@dataclass(frozen=True)
class Cube:
    origin: Point3D
    side: float
    wire_type = CubeType

    def __post_init__(self):
        positive_length(self.side, "Side length")

    def __str__(self):
        return f"Cube at {self.origin}, side {self.side:g}"

    def center(self):
        return self.origin

    @cached_property
    def mesh(self):
        corners = np.array(
            [
                (-1, -1, -1),
                (1, -1, -1),
                (1, 1, -1),
                (-1, 1, -1),
                (-1, -1, 1),
                (1, -1, 1),
                (1, 1, 1),
                (-1, 1, 1),
            ]
        )
        faces = [
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (1, 2, 6),
            (1, 6, 5),
            (2, 3, 7),
            (2, 7, 6),
            (3, 0, 4),
            (3, 4, 7),
        ]
        return Mesh(self.origin.xyz + corners * (self.side / 2), faces)


@dataclass(frozen=True)
class Sphere:
    origin: Point3D
    radius: float
    resolution: int = 24
    wire_type = SphereType

    def __post_init__(self):
        positive_length(self.radius, "Radius")
        n = self.resolution
        if not isinstance(n, Real) or not 3 <= n <= 256 or int(n) != n:
            raise ValueError("Sphere resolution must be a whole number from 3 to 256.")

    def __str__(self):
        return f"Sphere at {self.origin}, radius {self.radius:g}"

    def center(self):
        return self.origin

    @cached_property
    def mesh(self):
        sectors = int(self.resolution)
        bands = max(2, (sectors + 1) // 2)
        latitude = np.linspace(0, np.pi, bands + 1)[1:-1, None]
        longitude = np.arange(sectors) * (2 * np.pi / sectors)
        x = np.sin(latitude) * np.cos(longitude)
        y = np.sin(latitude) * np.sin(longitude)
        z = np.broadcast_to(np.cos(latitude), x.shape)
        rings = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        vertices = np.vstack(((0, 0, 1), rings, (0, 0, -1)))

        index = np.arange(1, len(rings) + 1).reshape(-1, sectors)
        neighbor = np.roll(index, -1, axis=1)
        caps = np.column_stack((np.zeros(sectors, int), index[0], neighbor[0]))
        base = np.column_stack((index[-1], np.full(sectors, len(vertices) - 1), neighbor[-1]))
        upper = np.stack((index[:-1], index[1:], neighbor[1:]), axis=-1).reshape(-1, 3)
        lower = np.stack((index[:-1], neighbor[1:], neighbor[:-1]), axis=-1).reshape(-1, 3)
        faces = np.vstack((caps, upper, lower, base))
        return Mesh(self.origin.xyz + self.radius * vertices, faces)
