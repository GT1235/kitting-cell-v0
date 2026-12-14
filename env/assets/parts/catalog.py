"""Industrial kitting parts: dimensions (mm) from published standards, materials, and grasp metadata.

Meshes are generated from these numbers by generate.py (see README.md for sources and licences).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# density g/cm^3 -> kg/m^3 below
STEEL, STAINLESS, ALUMINIUM, BRASS = 7850.0, 8000.0, 2700.0, 8500.0


@dataclass(frozen=True)
class PartSpec:
    builder: str
    standard: str
    material: str
    density: float              # kg/m^3
    dims: dict
    ref_mass_g: float           # published catalogue mass, for checking the generated mesh
    finish: str                 # key into FINISHES (visual material)
    friction: float             # sliding friction vs the table/tray (steel or aluminium on painted steel/ABS)
    notes: str = ""
    extra: dict = field(default_factory=dict)


CATALOG: dict[str, PartSpec] = {
    # ISO 4017 hex bolt M10x30, fully threaded, property class 8.8, zinc plated
    "hex_bolt_m10x30": PartSpec(
        "hex_bolt", "ISO 4017 M10x30", "steel 8.8, zinc plated", STEEL,
        dict(d=10.0, k=6.4, s=16.0, l=30.0, b=30.0, pitch=1.5), ref_mass_g=26.0, finish="zinc", friction=0.45,
        notes="lies on its side and can roll/rock on the hex head; graspable only across the shank"),
    # ISO 4032 hex nut M16, plain steel (oiled)
    "hex_nut_m16": PartSpec(
        "hex_nut", "ISO 4032 M16", "steel class 8, plain oiled", STEEL,
        dict(s=24.0, m=14.8, d=16.0), ref_mass_g=33.3, finish="dark_steel", friction=0.35,
        notes="hexagonal, 60 deg symmetric; grasp across flats (24 mm)"),
    # ISO 4032 hex nut M12: the distractor; same material and look as the M16, only smaller
    "hex_nut_m12": PartSpec(
        "hex_nut", "ISO 4032 M12", "steel class 8, zinc plated", STEEL,
        dict(s=18.0, m=10.8, d=12.0), ref_mass_g=15.9, finish="zinc", friction=0.45,
        notes="look-alike distractor for the M16 nut"),
    # Rigid one-piece shaft coupler, 8 mm bore (NEMA 17 lead-screw size), aluminium 6061, two M4 set screws
    "shaft_coupler_8mm": PartSpec(
        "shaft_coupler", "catalogue rigid set-screw coupler D20 L25 bore 8", "aluminium 6061, clear anodised",
        ALUMINIUM, dict(D=20.0, L=25.0, bore=8.0, screw=4.0), ref_mass_g=17.0, finish="aluminium", friction=0.6,
        notes="round, lighter, brighter; grasp anywhere around the circumference"),
    # 608-2RS deep groove ball bearing (DIN 625 / ISO 15 dimensions)
    "bearing_608": PartSpec(
        "ball_bearing", "608-2RS (ISO 15) 8x22x7", "chrome steel 52100, rubber seals", STEEL,
        dict(D=22.0, d=8.0, B=7.0), ref_mass_g=12.0, finish="bright_steel", friction=0.3,
        notes="only 7 mm tall lying flat; at the limit of a top-down pinch with the SO-101 pads"),
    # ISO 7089 flat washer M10
    "washer_m10": PartSpec(
        "washer", "ISO 7089 M10 (10.5 x 20 x 2)", "steel, zinc plated", STEEL,
        dict(d1=10.5, d2=20.0, h=2.0), ref_mass_g=4.4, finish="zinc", friction=0.45,
        notes="2 mm thick: cannot be pinched off a flat table top-down; needs a slide or a suction cup"),
    # M4 x 20 hex standoff, female-female, brass
    "hex_standoff_m4x20": PartSpec(
        "hex_standoff", "M4x20 F-F hex standoff, 7 mm AF", "brass, nickel plated", BRASS,
        dict(s=7.0, l=20.0, thread=3.3), ref_mass_g=6.0, finish="nickel", friction=0.4,
        notes="small; stands upright or lies and rolls"),
    # Zinc-plated steel angle bracket 25x25x20, 2.5 mm sheet
    "l_bracket_25": PartSpec(
        "l_bracket", "angle bracket 25x25x20, t=2.5", "steel sheet, zinc plated", STEEL,
        dict(a=25.0, b=25.0, w=20.0, t=2.5, hole=5.5), ref_mass_g=17.0, finish="zinc", friction=0.45,
        notes="2.5 mm flange is thinner than the closed SO-101 pad gap (5.8 mm): not pinchable as modelled"),
}

# MuJoCo material parameters (rgba, specular, shininess, reflectance)
FINISHES = {
    "zinc":         dict(rgba=(0.74, 0.76, 0.80, 1), specular=0.8, shininess=0.7, reflectance=0.15),
    "dark_steel":   dict(rgba=(0.34, 0.34, 0.36, 1), specular=0.6, shininess=0.5, reflectance=0.08),
    "bright_steel": dict(rgba=(0.80, 0.80, 0.82, 1), specular=1.0, shininess=0.9, reflectance=0.25),
    "aluminium":    dict(rgba=(0.86, 0.86, 0.88, 1), specular=0.5, shininess=0.4, reflectance=0.1),
    "nickel":       dict(rgba=(0.78, 0.77, 0.72, 1), specular=0.8, shininess=0.8, reflectance=0.15),
}
