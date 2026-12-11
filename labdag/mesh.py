"""Cartesian 3D points, primitives, and indexed triangle meshes."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from math import dist, isfinite
from numbers import Real
from operator import attrgetter
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import shapely
from numpy.typing import ArrayLike

import labdag as ld
from labdag.geometry import Shape

if TYPE_CHECKING:
    from labdag.mesh_preview import MeshPreview

MATRIX_DIMENSIONS = 2
SPACE_DIMENSIONS = 3
MIN_SPHERE_RESOLUTION = 3
MAX_SPHERE_RESOLUTION = 256

MESH_SUFFIXES = (".obj", ".stl", ".ply", ".off", ".glb", ".gltf")


def mesh_preview() -> tuple[MeshPreview, Callable[[Mesh | Cube | Sphere | None], None]]:
    """Builds an orbitable view of a mesh, a cube, or a sphere."""
    # That module builds its nodes on this one.
    from labdag.mesh_preview import MeshPreview  # noqa: PLC0415 - Load the Qt preview or editor only when requested.

    view = MeshPreview()
    return view, lambda value: view.set_mesh(value.mesh if isinstance(value, Cube | Sphere) else value)


def read_mesh(path: str | pathlib.Path) -> Mesh:
    """Reads triangle geometry from a local file in scene coordinates."""
    import trimesh

    path = pathlib.Path(path)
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
    wire_type: ClassVar[ld.DataType[Point3D]]

    def __post_init__(self) -> None:
        if not all(isinstance(n, Real) and not isinstance(n, bool) and isfinite(n) for n in self.xyz):
            raise ValueError("A 3D point requires three finite numbers.")

    @property
    def xyz(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def __str__(self) -> str:
        return f"{self.x:g}, {self.y:g}, {self.z:g}"

    @classmethod
    def parse(cls, text: str) -> Point3D:
        x, y, z = text.split(",")
        return cls(float(x), float(y), float(z))

    def distance(self, other: Point3D) -> float:
        return dist(self.xyz, other.xyz)

    def center(self) -> Point3D:
        return self

    def coordinates(self) -> dict[str, float]:
        return {"x": float(self.x), "y": float(self.y), "z": float(self.z)}


Point3DType = Point3D.wire_type = ld.register_type(
    ld.DataType(
        "Point3D",
        Point3D(0, 0, 0),
        "#6d86b5",
        parse=Point3D.parse,
        encode=Point3D.coordinates,
        decode=lambda data: Point3D(**data),
    )
)
MeshType: ld.DataType[Mesh] = ld.register_type(
    ld.DataType(
        "Mesh",
        color="#7976ad",
        encode=lambda m: {"vertices": m.vertices.tolist(), "faces": m.faces.tolist()},
        decode=lambda data: Mesh(**data),
        load_file=read_mesh,
        file_filter=f"Mesh files ({' '.join('*' + ext for ext in MESH_SUFFIXES)});;All files (*)",
    )
)
CubeType: ld.DataType[Cube] = ld.register_type(
    ld.DataType(
        "Cube",
        color="#718ac4",
        encode=lambda c: {"center": c.origin.coordinates(), "side": float(c.side)},
        decode=lambda data: Cube(Point3D(**data["center"]), data["side"]),
    )
)
ld.register_cast(CubeType, MeshType, attrgetter("mesh"))
SphereType: ld.DataType[Sphere] = ld.register_type(
    ld.DataType(
        "Sphere",
        color="#857bc0",
        encode=lambda s: {
            "center": s.origin.coordinates(),
            "radius": float(s.radius),
            "resolution": int(s.resolution),
        },
        decode=lambda data: Sphere(Point3D(**data["center"]), data["radius"], data["resolution"]),
    )
)
ld.register_cast(SphereType, MeshType, attrgetter("mesh"))


def numeric_rows(values: object, label: str) -> np.ndarray:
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
    if rows.ndim != MATRIX_DIMENSIONS or rows.shape[1] != SPACE_DIMENSIONS or rows.dtype.kind not in "iuf":
        raise ValueError(f"{label} requires rows of three numbers.")
    if not np.isfinite(rows).all():
        raise ValueError(f"{label} requires finite numbers.")
    return rows


class MeshRowsInput(ld.In):
    """Accepts editable JSON rows and numeric rows from List or Array wires."""

    def __init__(self):
        super().__init__(ld.Text | ld.List, "[]")

    def encode(self, value: str | np.ndarray) -> str:
        return value if isinstance(value, str) else json.dumps(value.tolist())

    def receive(self, value: object) -> str | np.ndarray | None:
        if value is None:
            return None
        rows = numeric_rows(value, self.name.capitalize())
        return value if isinstance(value, str) else rows


@dataclass(frozen=True, eq=False)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    wire_type = MeshType

    def __init__(self, vertices: ArrayLike | Sequence[Point3D], faces: ArrayLike) -> None:
        vertices = numeric_rows(vertices, "Vertices").astype(float)
        faces = numeric_rows(faces, "Faces")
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

    def __str__(self) -> str:
        return f"{len(self.vertices)} vertices, {len(self.faces)} faces"

    @cached_property
    def edges(self) -> np.ndarray:
        edges = self.faces[:, [(0, 1), (1, 2), (2, 0)]].reshape(-1, 2)
        return np.unique(np.sort(edges, axis=1), axis=0)

    @cached_property
    def face_areas(self) -> np.ndarray:
        a, b, c = self.vertices[self.faces].transpose(1, 0, 2)
        x, y, z = np.cross(b - a, c - a).T
        return np.hypot(np.hypot(x, y), z) / 2

    def center(self) -> Point3D | None:
        if not len(self.faces):
            return None
        centers = self.vertices[self.faces].mean(axis=1)
        centroid = np.average(centers, axis=0, weights=self.face_areas)
        return Point3D(*centroid)

    def project(self, plane: str) -> Shape:
        """Unites the projected face areas in the chosen plane's coordinate units."""
        axes = {"XY": (0, 1), "XZ": (0, 2), "YZ": (1, 2)}[plane]
        triangles = self.vertices[:, axes][self.faces]
        polygons = shapely.polygons(triangles)
        polygons = polygons[shapely.area(polygons) > 0]
        # Join adjacent faces on each side before overlapping the two silhouettes.
        front = shapely.is_ccw(shapely.get_exterior_ring(polygons))
        area = shapely.union(shapely.union_all(polygons[front]), shapely.union_all(polygons[~front]))
        return Shape.from_area(area)


def positive_length(value: object, name: str):
    if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite, positive number.")


@dataclass(frozen=True)
class Cube:
    origin: Point3D
    side: float
    wire_type = CubeType

    def __post_init__(self) -> None:
        positive_length(self.side, "Side length")

    def __str__(self) -> str:
        return f"Cube at {self.origin}, side {self.side:g}"

    def center(self) -> Point3D:
        return self.origin

    @cached_property
    def mesh(self) -> Mesh:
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
    resolution: float = 24
    wire_type = SphereType

    def __post_init__(self) -> None:
        positive_length(self.radius, "Radius")
        n = self.resolution
        if not isinstance(n, Real) or not MIN_SPHERE_RESOLUTION <= n <= MAX_SPHERE_RESOLUTION or int(n) != n:
            raise ValueError(
                f"Sphere resolution must be a whole number from {MIN_SPHERE_RESOLUTION} to {MAX_SPHERE_RESOLUTION}."
            )

    def __str__(self) -> str:
        return f"Sphere at {self.origin}, radius {self.radius:g}"

    def center(self) -> Point3D:
        return self.origin

    @cached_property
    def mesh(self) -> Mesh:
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
