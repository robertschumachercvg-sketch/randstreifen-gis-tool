#!/usr/bin/env python3
"""
GIS Web-Tool: Berechnung von Randstreifen und Pufferringen aus Feldgrenzen
Plattform: Streamlit / Folium / GeoPandas
"""

import io
import math
import os
import re
import tempfile
import zipfile
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd
import shapely
import streamlit as st
from shapely import affinity
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, box
from shapely.ops import unary_union
from streamlit_folium import st_folium

# Seitenkonfiguration
st.set_page_config(
    page_title="Randstreifen & Pufferring-Generator",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- GIS Hilfsfunktionen
def nur_polygone(geom):
    """Extrahiert alle Einzelpolygone einer Geometrie."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out = []
        for g in geom.geoms:
            out.extend(nur_polygone(g))
        return out
    return []


def ist_mini_quadrat(ring, seite_min=3.0, seite_max=4.0, verhaeltnis=1.2, fl_min=9.0, fl_max=16.0, fuellgrad=0.85):
    h = Polygon(ring)
    if not (fl_min <= h.area <= fl_max):
        return False
    mrr = h.minimum_rotated_rectangle
    c = list(mrr.exterior.coords)
    s = sorted(((c[k][0] - c[k + 1][0]) ** 2 + (c[k][1] - c[k + 1][1]) ** 2) ** 0.5 for k in range(2))
    if not (seite_min <= s[0] and s[1] <= seite_max):
        return False
    if s[1] / s[0] > verhaeltnis:
        return False
    return (h.area / mrr.area) >= fuellgrad


def ist_quadrat(geom, splitter=1.0, verhaeltnis=1.05, fuellgrad=0.98):
    if geom.area < splitter:
        return False
    mrr = geom.minimum_rotated_rectangle
    c = list(mrr.exterior.coords)
    s = sorted(((c[k][0] - c[k + 1][0]) ** 2 + (c[k][1] - c[k + 1][1]) ** 2) ** 0.5 for k in range(2))
    return s[0] > 0 and (s[1] / s[0]) <= verhaeltnis and (geom.area / mrr.area) >= fuellgrad


def ist_doppelquadrat(geom, splitter=1.0, mast_max_seite=10.0, fuellgrad=0.98):
    if geom.geom_type != "Polygon" or geom.interiors or geom.area < splitter:
        return False
    if geom.area > 2 * (mast_max_seite**2):
        return False
    c = list(geom.exterior.coords)
    kante = max(range(len(c) - 1), key=lambda i: math.dist(c[i], c[i + 1]))
    winkel = math.degrees(math.atan2(c[kante + 1][1] - c[kante][1], c[kante + 1][0] - c[kante][0]))
    g = affinity.rotate(geom, -winkel, origin="centroid")
    minx, miny, maxx, maxy = g.bounds
    w, h, a_val = maxx - minx, maxy - miny, g.area
    disk = (w + h) ** 2 - 2 * (w * h + a_val)
    if disk < 0:
        return False
    tol = (1 - fuellgrad) * a_val
    for s in {((w + h) + math.sqrt(disk)) / 2, ((w + h) - math.sqrt(disk)) / 2}:
        if s <= 0 or s > min(w, h) + 0.01 or s < max(w, h) / 2 - 0.01 or s > mast_max_seite:
            continue
        for form in (
            box(minx, miny, minx + s, miny + s).union(box(maxx - s, maxy - s, maxx, maxy)),
            box(minx, maxy - s, minx + s, maxy).union(box(maxx - s, miny, maxx, miny + s)),
        ):
            if form.symmetric_difference(g).area <= tol:
                return True
    return False


def ohne_ring(geom, ohne_ring_bis=0.0, splitter=1.0):
    return geom.area <= ohne_ring_bis or ist_quadrat(geom, splitter=splitter) or ist_doppelquadrat(geom, splitter=splitter)


def _ring_bereinigen(coords, punkt_toleranz=0.01, spitze_winkel=20.0, spitze_flaeche=5.0, protokoll=None, kennung=None):
    if protokoll is None:
        protokoll = []
    if kennung is None:
        kennung = {}
    pts = [tuple(c[:2]) for c in coords[:-1]]
    n_vorher = len(pts)
    pts = [p for i, p in enumerate(pts) if math.dist(p, pts[i - 1]) >= punkt_toleranz] or pts
    if n_vorher - len(pts):
        protokoll.append({**kennung, "FEHLER": "Doppelte Punkte", "ANZAHL": n_vorher - len(pts), "AKTION": "entfernt"})

    gemeldet = set()
    geaendert = True
    while geaendert and len(pts) > 3:
        geaendert = False
        for i in range(len(pts)):
            a_, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            v1 = (a_[0] - b[0], a_[1] - b[1])
            v2 = (c[0] - b[0], c[1] - b[1])
            l1, l2 = math.hypot(*v1), math.hypot(*v2)
            if l1 < punkt_toleranz or l2 < punkt_toleranz:
                del pts[i]
                geaendert = True
                break
            cosw = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
            winkel = math.degrees(math.acos(cosw))
            if winkel >= spitze_winkel:
                continue
            flaeche = abs(v1[0] * v2[1] - v1[1] * v2[0]) / 2
            eintrag = {
                **kennung,
                "ANZAHL": 1,
                "WINKEL": round(winkel, 2),
                "FLAECHE": round(flaeche, 3),
                "X": round(b[0], 2),
                "Y": round(b[1], 2),
            }
            if flaeche <= spitze_flaeche:
                protokoll.append({**eintrag, "FEHLER": "Rückläufer" if winkel < 0.5 else "Zacke", "AKTION": "Punkt entfernt"})
                del pts[i]
                geaendert = True
                break
            if b not in gemeldet:
                gemeldet.add(b)
                protokoll.append({**eintrag, "FEHLER": "Spitzer Winkel", "AKTION": "nur gemeldet – bitte prüfen"})
    return pts


def geometrien_pruefen(gdf, layer_name, id_col, punkt_toleranz=0.01, spitze_winkel=20.0, spitze_flaeche=5.0, splitter=1.0):
    protokoll = []
    neu = []
    for idx, r in gdf.iterrows():
        fid = str(r[id_col]) if id_col in gdf.columns else str(idx)
        g = r.geometry
        if not g.is_valid:
            protokoll.append({
                "LAYER": layer_name,
                "ID": fid,
                "RING": "",
                "FEHLER": "Ungültig",
                "ANZAHL": 1,
                "AKTION": f"make_valid ({shapely.is_valid_reason(g)})",
            })
            g = shapely.make_valid(g)
        teile = []
        for t_nr, p in enumerate(nur_polygone(g), start=1):
            kenn = {"LAYER": layer_name, "ID": fid}
            aussen = _ring_bereinigen(
                list(p.exterior.coords), punkt_toleranz, spitze_winkel, spitze_flaeche, protokoll, {**kenn, "RING": f"T{t_nr} außen"}
            )
            innen = []
            for l_nr, ring in enumerate(p.interiors, start=1):
                rk = {**kenn, "RING": f"T{t_nr} Loch {l_nr}"}
                lp = _ring_bereinigen(list(ring.coords), punkt_toleranz, spitze_winkel, spitze_flaeche, protokoll, rk)
                fl = Polygon(lp).area if len(lp) >= 3 else 0.0
                if fl < splitter:
                    protokoll.append({
                        **rk,
                        "FEHLER": "Loch ohne Fläche",
                        "ANZAHL": 1,
                        "FLAECHE": round(fl, 3),
                        "AKTION": "Loch entfernt",
                    })
                    continue
                innen.append(lp)
            if len(aussen) >= 3:
                teile.extend(nur_polygone(shapely.make_valid(Polygon(aussen, innen))))
        neu.append(unary_union(teile) if len(teile) > 1 else (teile[0] if teile else Polygon()))
    res_gdf = gdf.copy()
    res_gdf["geometry"] = neu
    return res_gdf, protokoll


def splitter_einschmelzen(teile, min_flaeche):
    gross = [t for t in teile if t["geom"].area >= min_flaeche]
    klein = [t for t in teile if t["geom"].area < min_flaeche]
    verworfen = 0.0
    for k in klein:
        best, best_len = None, 0.0
        for g in gross:
            l = k["geom"].boundary.intersection(g["geom"].boundary).length
            if l > best_len:
                best, best_len = g, l
        if best is not None:
            best["geom"] = unary_union([best["geom"], k["geom"]])
        else:
            verworfen += k["geom"].area
    return gross, verworfen


def entpacke_und_lade_shp(uploaded_file, target_crs=25833):
    """Extrahiert ein hochgeladenes ZIP-Archiv in ein temporäres Verzeichnis und lädt das Shapefile."""
    temp_dir = tempfile.mkdtemp()
    with zipfile.ZipFile(uploaded_file, "r") as z:
        z.extractall(temp_dir)

    shp_files = list(Path(temp_dir).glob("*.shp"))
    if not shp_files:
        shp_files = list(Path(temp_dir).rglob("*.shp"))

    if not shp_files:
        raise FileNotFoundError("Keine .shp-Datei im ZIP-Archiv gefunden!")

    shp_path = shp_files[0]
    gdf = gpd.read_file(shp_path)
    if gdf.crs is None:
        gdf.set_crs(epsg=4326, inplace=True)
    gdf = gdf.to_crs(epsg=target_crs)
    gdf["geometry"] = shapely.make_valid(gdf.geometry.values)
    return gdf, shp_path.stem


# --- UI
st.title("🌾 Feldgrenzen & Randstreifen Visualisierungstool")
st.caption("Berechnung von Abstandsringen um Sölle, Biotope und Inselflächen")

# Sidebar
st.sidebar.header("⚙️ Einstellungen")
ziel_crs = st.sidebar.number_input("Ziel-CRS (EPSG)", value=25833, step=1, help="Metrisches Ziel-System (z. B. 25833 für UTM 33N, 25832 für UTM 32N)")
ringbreite = st.sidebar.slider("Ringbreite / Randstreifen (m)", min_value=1.0, max_value=24.0, value=6.0, step=0.5)
min_breite = st.sidebar.slider("Minimale Splitter-Breite (m)", min_value=0.2, max_value=5.0, value=1.0, step=0.1)

st.sidebar.subheader("Filter & Erkennung")
soll_regex = st.sidebar.text_input("Soll-Regex", value=r"\bSoll\b")
pruefung_aktiv = st.sidebar.checkbox("Geometrieprüfung (Zacken/Rückläufer)", value=True)

# Upload-Bereich
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Feldgrenzen")
    grenzen_zip = st.file_uploader("Feldgrenzen als ZIP (.zip)", type=["zip"], key="grenzen")

with col2:
    st.subheader("2. Teilflächen (Optional)")
    teilflaechen_zip = st.file_uploader(
        "Teilflächen als ZIP (optional)",
        type=["zip"],
        key="teilflaechen",
        help="Falls leer, werden die inneren Löcher (Inseln) der Feldgrenze verwendet.",
    )

if grenzen_zip:
    try:
        with st.spinner("Shapefiles werden eingelesen..."):
            gdf_grenzen, name_grenzen = entpacke_und_lade_shp(grenzen_zip, target_crs=ziel_crs)
            if teilflaechen_zip:
                gdf_flaechen, _ = entpacke_und_lade_shp(teilflaechen_zip, target_crs=ziel_crs)
            else:
                gdf_flaechen = gdf_grenzen.copy()

        st.success(f"Datensatz erfolgreich geladen ({len(gdf_grenzen)} Geometrie/n).")

        col_name = st.selectbox(
            "Feldnamens-Attribut:",
            options=list(gdf_grenzen.columns),
            index=list(gdf_grenzen.columns).index("field_name") if "field_name" in gdf_grenzen.columns else 0,
        )

        col_code = st.selectbox(
            "Code-Attribut:",
            options=list(gdf_flaechen.columns),
            index=list(gdf_flaechen.columns).index("CODE_BEZ") if "CODE_BEZ" in gdf_flaechen.columns else 0,
        )

        if st.button("🚀 Berechnung & Visualisierung starten", type="primary"):
            with st.spinner("Pufferringe und Geometriebilanz werden berechnet..."):
                protokoll_gesamt = []
                if pruefung_aktiv:
                    gdf_grenzen, p1 = geometrien_pruefen(gdf_grenzen, "Grenzen", col_name)
                    gdf_flaechen, p2 = geometrien_pruefen(gdf_flaechen, "Teilflaechen", col_code)
                    protokoll_gesamt = p1 + p2

                # 1. Bereinigen
                attr_spalten = [c for c in gdf_grenzen.columns if c != "geometry"]
                fsidx = gdf_grenzen.sindex
                zeilen_g1 = []

                for pos, (_, r) in enumerate(gdf_grenzen.iterrows()):
                    for p in nur_polygone(r.geometry):
                        behalten = [i for i in p.interiors if ist_mini_quadrat(i)]
                        entf = [i for i in p.interiors if not ist_mini_quadrat(i)]
                        geom = Polygon(p.exterior, behalten)

                        andere = [gdf_grenzen.geometry.iloc[j] for j in fsidx.query(geom, predicate="intersects") if j != pos]
                        if andere:
                            fremd_geom = geom.intersection(unary_union(andere))
                            if fremd_geom.area >= 1.0:
                                geom = geom.difference(unary_union(andere))
                                teile = [q for q in nur_polygone(geom) if q.area >= 1.0]
                                geom = unary_union(teile) if teile else Polygon()

                        zeilen_g1.append({**{c: r[c] for c in attr_spalten}, "geometry": geom})

                gdf_g1 = gpd.GeoDataFrame(zeilen_g1, geometry="geometry", crs=ziel_crs)

                # 2. Sölle & Löcher
                rx = re.compile(soll_regex, re.IGNORECASE)
                code_series = gdf_flaechen[col_code].astype(str)
                treffer_soll = code_series.apply(lambda v: bool(rx.search(v)))

                soelle = gdf_flaechen[treffer_soll].copy()
                soelle["_sid"] = soelle.index.astype(str)
                soelle = soelle.explode(index_parts=False)
                soelle = soelle[soelle.geom_type == "Polygon"]
                soelle["_art"] = "Soll"

                soll_quad = soelle.geometry.apply(lambda g: ohne_ring(g))
                quadrate = [{"_sid": sid, "geometry": g} for sid, g in zip(soelle.loc[soll_quad, "_sid"], soelle.loc[soll_quad].geometry)]
                soelle = soelle[~soll_quad]

                loecher = []
                for idx, r in gdf_flaechen.iterrows():
                    for p in nur_polygone(r.geometry):
                        for nr, ring in enumerate(p.interiors, start=1):
                            h = Polygon(ring)
                            if h.area >= 1.0:
                                sid = f"L{idx}/{nr}"
                                (quadrate if ohne_ring(h) else loecher).append({"_sid": sid, "geometry": h})

                loecher_gdf = (
                    gpd.GeoDataFrame(loecher, geometry="geometry", crs=ziel_crs)
                    if loecher
                    else gpd.GeoDataFrame({"_sid": []}, geometry=[], crs=ziel_crs)
                )
                loecher_gdf["_art"] = "Loch"

                mini_al_gdf = (
                    gpd.GeoDataFrame(quadrate, geometry="geometry", crs=ziel_crs)
                    if quadrate
                    else gpd.GeoDataFrame({"_sid": []}, geometry=[], crs=ziel_crs)
                )

                inseln = pd.concat([soelle[["_sid", "_art", "geometry"]], loecher_gdf[["_sid", "_art", "geometry"]]], ignore_index=True)
                inseln = gpd.GeoDataFrame(inseln, geometry="geometry", crs=ziel_crs)

                # 3. Pufferringe
                ausgabe = []
                for _, r in gdf_g1.iterrows():
                    feld = r.geometry
                    s_feld = inseln[inseln.intersects(feld)] if len(inseln) else inseln
                    m_feld = mini_al_gdf[mini_al_gdf.intersects(feld)] if len(mini_al_gdf) else mini_al_gdf

                    stanz = list(s_feld.geometry.values) + list(m_feld.geometry.values)
                    s_union = unary_union(stanz) if stanz else None
                    feld2 = feld.difference(s_union) if s_union is not None else feld

                    teile2 = [p for p in nur_polygone(feld2) if p.area >= 1.0 and (2 * p.area / p.length) >= min_breite]
                    feld2 = unary_union(teile2) if teile2 else Polygon()

                    teile = []
                    if len(s_feld):
                        puffer = [(sid, art, g.buffer(ringbreite, quad_segs=16)) for sid, art, g in zip(s_feld["_sid"], s_feld["_art"], s_feld.geometry)]
                        ring_union = unary_union([b for _, _, b in puffer]).difference(s_union)
                        for komp in nur_polygone(ring_union):
                            ring_im_feld = komp.intersection(feld2)
                            for p in nur_polygone(ring_im_feld):
                                teile.append({"typ": "Ring", "geom": p})
                        ring_ges = unary_union([t["geom"] for t in teile]) if teile else Polygon()
                        rest = feld2.difference(ring_ges)
                    else:
                        rest = feld2

                    for p in nur_polygone(rest):
                        teile.append({"typ": "Rest", "geom": p})

                    teile, _ = splitter_einschmelzen(teile, 1.0)

                    for t in teile:
                        ausgabe.append({
                            **{c: r[c] for c in attr_spalten},
                            "TYP": t["typ"],
                            "BREITE_M": ringbreite if t["typ"] == "Ring" else 0.0,
                            "FLAECHE_HA": round(t["geom"].area / 1e4, 4),
                            "geometry": t["geom"],
                        })

                erg_gdf = gpd.GeoDataFrame(ausgabe, geometry="geometry", crs=ziel_crs)

                ist_ring = erg_gdf["TYP"] == "Ring"
                nr = erg_gdf[ist_ring].groupby(col_name).cumcount() + 1
                erg_gdf["RING_NAME"] = ""
                erg_gdf.loc[ist_ring, "RING_NAME"] = [f"Ring {n}" for n in nr]
                erg_gdf["SCHLAG"] = erg_gdf[col_name]
                erg_gdf.loc[ist_ring, col_name] = erg_gdf.loc[ist_ring, "SCHLAG"].astype(str) + " " + erg_gdf.loc[ist_ring, "RING_NAME"]

                st.session_state["result_gdf"] = erg_gdf
                st.session_state["protokoll"] = pd.DataFrame(protokoll_gesamt)
                st.session_state["done"] = True

        if st.session_state.get("done", False):
            erg_gdf = st.session_state["result_gdf"]
            st.divider()
            st.subheader("📊 Kennzahlen & Visualisierung")

            c1, c2, c3 = st.columns(3)
            c1.metric("Anzahl Ring-Polygone", (erg_gdf["TYP"] == "Ring").sum())
            c2.metric("Anzahl Restflächen", (erg_gdf["TYP"] == "Rest").sum())
            c3.metric("Gesamtfläche", f"{erg_gdf['FLAECHE_HA'].sum():.2f} ha")

            # Interaktive Folium-Karte
            st.markdown("#### 🗺️ Vor-Ort-Kartenansicht")
            gdf_wgs84 = erg_gdf.to_crs(epsg=4326)
            b = gdf_wgs84.total_bounds
            m = folium.Map(location=[(b[1] + b[3]) / 2, (b[0] + b[2]) / 2], zoom_start=14)

            # Satelliten-Hintergrundkarte hinzufügen
            folium.TileLayer(
                tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
                attr="Google Satellite",
                name="Google Satellit",
            ).add_to(m)

            for _, row in gdf_wgs84.iterrows():
                farbe = "#e74c3c" if row["TYP"] == "Ring" else "#27ae60"
                folium.GeoJson(
                    row.geometry,
                    style_function=lambda x, col=farbe: {
                        "fillColor": col,
                        "color": "#ffffff",
                        "weight": 1.5,
                        "fillOpacity": 0.55 if col == "#e74c3c" else 0.4,
                    },
                    tooltip=f"{row[col_name]} ({row['TYP']}): {row['FLAECHE_HA']} ha",
                ).add_to(m)

            folium.LayerControl().add_to(m)
            st_folium(m, width=1200, height=520)

            # Export
            st.markdown("#### 💾 Shapefile Download")
            with tempfile.TemporaryDirectory() as export_dir:
                out_name = f"{name_grenzen}_mit_Ringen"
                p = Path(export_dir) / f"{out_name}.shp"
                erg_gdf.to_file(p, encoding="UTF-8")
                Path(export_dir, f"{out_name}.cpg").write_text("UTF-8", encoding="ascii")

                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zo:
                    for f in Path(export_dir).glob(f"{out_name}.*"):
                        zo.write(f, arcname=f.name)
                buf.seek(0)

                st.download_button(
                    label="📥 Ergebnis-Shapefile herunterladen (.zip)",
                    data=buf,
                    file_name=f"{out_name}.zip",
                    mime="application/zip",
                    type="primary",
                )

    except Exception as e:
        st.error(f"Fehler: {str(e)}")
else:
    st.info("Bitte laden Sie links eine Feldgrenzen-ZIP-Datei hoch.")
