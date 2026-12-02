// <brep-viewer>: the documentation's interactive viewer of B-rep meshes.
//
//   <brep-viewer example="box"></brep-viewer>
//   <brep-viewer example="home" views="cad|remeshed" color="angle"></brep-viewer>
//
// example names a gallery example (docs/gallery/*.yaml). Its views, labels, coloring and camera
// come from its viewer.json, in the gallery's assets (docs/gallery/assets/<id>/, found next to this
// script), written by docs/tools/build_gallery.py. The attributes views (some of the example's
// views, by name: "cad|remeshed"), labels ("CAD|Remeshed"), color (face, angle or plain), camera
// ("1,0.6,1.6") and zoom override them.
//
// The views are side by side. The 3D views share one camera, the 2D views (a parameter domain)
// another. Each view is a triangle mesh, colored by B-rep face (a color per face, neighbouring
// faces apart), by smallest angle or plain, drawn with its triangles' edges, its B-rep edges as
// lines and its B-rep vertices as points. Hovering shows the face, edge and vertex under the
// pointer, and highlights them in every view. The viewer starts when it scrolls into view and
// stops (releasing its WebGL context) when it leaves.
//
// Adapted from wildmeshing-toolkit's <wmtk-viewer> (docs/viewer/src/wmtk-viewer.js in
// https://github.com/wildmeshing/wildmeshing-toolkit), MIT license, Copyright (c) 2021
// geometryprocessing.
//
// Built into docs/assets/viewer/brep-viewer.min.js by `npm run build` in docs/viewer.

import {
    BufferAttribute,
    BufferGeometry,
    Color,
    DoubleSide,
    Mesh,
    MOUSE,
    OrthographicCamera,
    PerspectiveCamera,
    Points,
    Raycaster,
    Scene,
    ShaderMaterial,
    TOUCH,
    Vector2,
    Vector3,
    WebGLRenderer,
} from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";

// ---------------------------------------------------------------------------------------------
// The asset: "BRV1", a little-endian uint32 header length, a JSON header, zero padding to 4
// bytes, then the arrays the header lists by offset (from the end of the padding), type and
// count; gzipped. See docs/developer/viewer.md.

const TYPES = {
    uint8: Uint8Array,
    uint16: Uint16Array,
    uint32: Uint32Array,
    int32: Int32Array,
    float32: Float32Array,
};

async function fetchAsset(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status} ${response.statusText}`);
    let bytes = new Uint8Array(await response.arrayBuffer());
    // GitHub Pages serves .gz files as they are; a server that sets Content-Encoding has
    // already decompressed them.
    if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
        const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
        bytes = new Uint8Array(await new Response(stream).arrayBuffer());
    }
    return parseAsset(bytes.buffer);
}

function parseAsset(buffer) {
    const magic = new TextDecoder().decode(new Uint8Array(buffer, 0, 4));
    if (magic !== "BRV1") throw new Error("not a .brv file");
    const headerLength = new DataView(buffer).getUint32(4, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLength)));
    const base = Math.ceil((8 + headerLength) / 4) * 4;
    const arrays = {};
    for (const [name, a] of Object.entries(header.arrays)) {
        arrays[name] = new TYPES[a.type](buffer, base + a.offset, a.count);
    }
    // Positions are quantized to uint16 per axis over the bounding box.
    const [lo, hi] = header.bbox;
    const q = arrays.positions;
    const positions = new Float32Array(q.length);
    for (let i = 0; i < q.length; ++i) {
        const k = i % 3;
        positions[i] = lo[k] + (q[i] / 65535) * (hi[k] - lo[k]);
    }
    return { header, arrays, positions };
}

// ---------------------------------------------------------------------------------------------
// Colors. The meshes' material writes its colors out as they are, so these are as displayed.

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
const SURFACE = rgb("#c9d3de");
// The B-rep faces' colors: the builder colors the faces' adjacency with these eight, so that two
// faces that share an edge differ (docs/tools/build_gallery.py, PALETTE_SIZE).
const FACE_HEX = ["#8db6e3", "#f2b179", "#9fd38f", "#ea9a9a", "#c3aee0", "#f1dc7c", "#82cfc6", "#e3a8c9"];
const FACES = FACE_HEX.map(rgb);
// The smallest angle, from 0 to 60 degrees: dark red to pale yellow, so that slivers stand out.
const ANGLE_HEX = ["#800026", "#e31a1c", "#fd8d3c", "#fed976", "#ffffcc"];
const ANGLE_RAMP = ANGLE_HEX.map(rgb);
const ANGLE_MAX = 60;

function angleColor(degrees) {
    const t = Math.min(1, Math.max(0, degrees / ANGLE_MAX)) * (ANGLE_RAMP.length - 1);
    const i = Math.min(ANGLE_RAMP.length - 2, Math.floor(t));
    const a = ANGLE_RAMP[i], b = ANGLE_RAMP[i + 1], s = t - i;
    return [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]), a[2] + s * (b[2] - a[2])];
}

const THEMES = {
    light: { wire: rgb("#30363d"), edge: "#14181d", highlight: "#0a66d8", point: rgb("#ffffff"), ring: rgb("#14181d") },
    dark: { wire: rgb("#22262c"), edge: "#0b0d10", highlight: "#4aa3ff", point: rgb("#f0f0f0"), ring: rgb("#0b0d10") },
};

// Lines and points over a mesh are moved this fraction of their distance towards the camera, so
// that the triangles they lie on do not hide them.
const DEPTH_BIAS = 0.003;

// ---------------------------------------------------------------------------------------------
// Materials

// The triangles: flat shading from screen-space derivatives (no normals needed), two lights, the
// triangles' edges from barycentric coordinates, and the hovered B-rep face lightened.
function meshMaterial(theme) {
    return new ShaderMaterial({
        uniforms: { wire: { value: 1.0 }, wireColor: { value: new Vector3(...theme.wire) }, highlight: { value: -1 } },
        side: DoubleSide,
        // Behind the B-rep edges that lie on them.
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
        vertexShader: /* glsl */ `
            attribute vec3 bary;
            attribute vec3 color;
            attribute float face;
            uniform float highlight;
            varying vec3 vBary;
            varying vec3 vColor;
            varying vec3 vView;
            varying float vHighlight;
            void main() {
                vBary = bary;
                vColor = color;
                vHighlight = highlight >= 0.0 && abs(face - highlight) < 0.5 ? 1.0 : 0.0;
                vec4 mv = modelViewMatrix * vec4(position, 1.0);
                vView = mv.xyz;
                gl_Position = projectionMatrix * mv;
            }`,
        fragmentShader: /* glsl */ `
            uniform float wire;
            uniform vec3 wireColor;
            varying vec3 vBary;
            varying vec3 vColor;
            varying vec3 vView;
            varying float vHighlight;
            void main() {
                vec3 n = normalize(cross(dFdx(vView), dFdy(vView)));
                // A headlight and a light from above, both two-sided, applied in linear light.
                float light = 0.6 * abs(dot(n, normalize(-vView))) + 0.4 * abs(dot(n, normalize(vec3(-0.3, 0.8, 0.5))));
                vec3 c = mix(vColor, vec3(1.0), 0.45 * vHighlight) * pow(0.25 + 0.75 * light, 1.0 / 2.2);
                vec3 d = fwidth(vBary);
                vec3 a = smoothstep(vec3(0.0), d * 1.2, vBary);
                float edge = 1.0 - min(min(a.x, a.y), a.z);
                // Fade the edges of triangles a few pixels wide, which would otherwise fill
                // dense regions with the edge color.
                float fade = 1.0 - smoothstep(0.08, 0.35, max(max(d.x, d.y), d.z));
                gl_FragColor = vec4(mix(c, wireColor, edge * wire * 0.6 * fade), 1.0);
            }`,
    });
}

// The B-rep edges: lines a few pixels wide (three.js's LineMaterial), moved towards the camera.
function lineMaterial(color, width) {
    const material = new LineMaterial({ color: new Color(color), linewidth: width, worldUnits: false });
    material.onBeforeCompile = (shader) => {
        shader.vertexShader = shader.vertexShader.replace(
            "vec4 end = modelViewMatrix * vec4( instanceEnd, 1.0 );",
            `vec4 end = modelViewMatrix * vec4( instanceEnd, 1.0 );
            if ( projectionMatrix[ 2 ][ 3 ] == - 1.0 ) {
                start.xyz *= 1.0 - ${DEPTH_BIAS.toFixed(4)};
                end.xyz *= 1.0 - ${DEPTH_BIAS.toFixed(4)};
            }`);
    };
    return material;
}

// The B-rep vertices: round dots of a fixed size in pixels, with a ring.
function pointMaterial(theme, size) {
    return new ShaderMaterial({
        uniforms: {
            size: { value: size },
            pixelRatio: { value: 1 },
            fill: { value: new Vector3(...theme.point) },
            ring: { value: new Vector3(...theme.ring) },
        },
        vertexShader: /* glsl */ `
            uniform float size;
            uniform float pixelRatio;
            void main() {
                vec4 mv = modelViewMatrix * vec4(position, 1.0);
                if (projectionMatrix[2][3] == -1.0) mv.xyz *= 1.0 - ${(2 * DEPTH_BIAS).toFixed(4)};
                gl_Position = projectionMatrix * mv;
                gl_PointSize = size * pixelRatio;
            }`,
        fragmentShader: /* glsl */ `
            uniform vec3 fill;
            uniform vec3 ring;
            void main() {
                float r = length(gl_PointCoord * 2.0 - 1.0);
                if (r > 1.0) discard;
                gl_FragColor = vec4(r > 0.55 ? ring : fill, 1.0);
            }`,
    });
}

// ---------------------------------------------------------------------------------------------
// One view: an asset, its scene and what is drawn of it.

class Panel {
    constructor(asset, view, theme) {
        this.asset = asset;
        this.name = view.name;
        this.label = view.label;
        this.dim = asset.header.dim;
        this.scene = new Scene();
        const a = asset.arrays, P = asset.positions;
        this.triangleCount = a.triangles ? a.triangles.length / 3 : 0;
        this.material = meshMaterial(theme);
        if (this.triangleCount) {
            this.mesh = new Mesh(this.triangleGeometry(), this.material);
            this.scene.add(this.mesh);
        }
        // B-rep edges: their segments, and for each B-rep edge its segments (the hover's highlight).
        this.lineMaterial = lineMaterial(theme.edge, 2.25);
        this.highlightMaterial = lineMaterial(theme.highlight, 4.5);
        this.segments = null;
        if (a.lines) {
            const L = a.lines, n = L.length / 2;
            this.segments = new Float32Array(6 * n);
            for (let s = 0; s < n; ++s) {
                this.segments.set(P.subarray(3 * L[2 * s], 3 * L[2 * s] + 3), 6 * s);
                this.segments.set(P.subarray(3 * L[2 * s + 1], 3 * L[2 * s + 1] + 3), 6 * s + 3);
            }
            const g = new LineSegmentsGeometry().setPositions(this.segments);
            this.lines = new LineSegments2(g, this.lineMaterial);
            this.lines.renderOrder = 1;
            this.scene.add(this.lines);
            this.edgeSegments = new Map();
            if (a.line_id) {
                for (let s = 0; s < n; ++s) {
                    const id = a.line_id[s];
                    if (id < 0) continue;
                    if (!this.edgeSegments.has(id)) this.edgeSegments.set(id, []);
                    this.edgeSegments.get(id).push(s);
                }
            }
        }
        // B-rep vertices.
        this.pointMaterial = pointMaterial(theme, 7);
        this.highlightPointMaterial = pointMaterial({ ...theme, point: rgb(theme.highlight) }, 12);
        if (a.points) {
            const pos = new Float32Array(3 * a.points.length);
            for (let i = 0; i < a.points.length; ++i) pos.set(P.subarray(3 * a.points[i], 3 * a.points[i] + 3), 3 * i);
            this.pointPositions = pos;
            const g = new BufferGeometry();
            g.setAttribute("position", new BufferAttribute(pos, 3));
            this.points = new Points(g, this.pointMaterial);
            this.points.renderOrder = 2;
            this.scene.add(this.points);
        }
        this.highlighted = { edge: null, vertex: null };
    }

    // The colors of the triangles' edges, the B-rep edges and the B-rep vertices.
    setTheme(theme) {
        this.material.uniforms.wireColor.value.set(...theme.wire);
        this.lineMaterial.color.set(theme.edge);
        this.highlightMaterial.color.set(theme.highlight);
        this.pointMaterial.uniforms.fill.value.set(...theme.point);
        this.pointMaterial.uniforms.ring.value.set(...theme.ring);
        this.highlightPointMaterial.uniforms.fill.value.set(...rgb(theme.highlight));
        this.highlightPointMaterial.uniforms.ring.value.set(...theme.ring);
    }

    // Non-indexed triangles: per corner, its position, its barycentric unit vector, its B-rep
    // face and its triangle's color (set by color()).
    triangleGeometry() {
        const a = this.asset.arrays, P = this.asset.positions, T = a.triangles, n = this.triangleCount;
        const pos = new Float32Array(9 * n);
        const bary = new Float32Array(9 * n);
        const face = new Float32Array(3 * n).fill(-1);
        for (let f = 0; f < n; ++f) {
            for (let k = 0; k < 3; ++k) {
                const v = T[3 * f + k];
                pos.set(P.subarray(3 * v, 3 * v + 3), 9 * f + 3 * k);
                bary[9 * f + 3 * k + k] = 1;
                if (a.face) face[3 * f + k] = a.face[f];
            }
        }
        const g = new BufferGeometry();
        g.setAttribute("position", new BufferAttribute(pos, 3));
        g.setAttribute("bary", new BufferAttribute(bary, 3));
        g.setAttribute("face", new BufferAttribute(face, 1));
        g.setAttribute("color", new BufferAttribute(new Float32Array(9 * n), 3));
        g.computeBoundingSphere();
        return g;
    }

    // The label and how many triangles: "Remeshed · 1,234 triangles" ("56 segments" for curves
    // alone), unless the label already gives the number.
    title() {
        const n = (this.triangleCount || (this.segments ? this.segments.length / 6 : 0)).toLocaleString("en-US");
        const count = `${n} ${this.triangleCount ? "triangles" : "segments"}`;
        return !this.label ? count : this.label.includes(n) ? this.label : `${this.label} · ${count}`;
    }

    // color: "face", "angle" or "plain".
    color(mode) {
        if (!this.mesh) return;
        const a = this.asset.arrays, n = this.triangleCount;
        const attribute = this.mesh.geometry.getAttribute("color");
        const out = attribute.array;
        const faceColor = a.face_color;
        for (let t = 0; t < n; ++t) {
            let c = SURFACE;
            if (mode === "face" && a.face && faceColor) {
                const k = faceColor[a.face[t]];
                if (k !== undefined && k < FACES.length) c = FACES[k];
            } else if (mode === "angle" && a.angle) {
                c = angleColor(a.angle[t] / 100);
            }
            for (let k = 0; k < 3; ++k) out.set(c, 9 * t + 3 * k);
        }
        attribute.needsUpdate = true;
    }

    // Highlight a B-rep face, edge and vertex (null for none) of this view.
    highlight({ face = null, edge = null, vertex = null }) {
        this.material.uniforms.highlight.value = face ?? -1;
        if (edge !== this.highlighted.edge) {
            if (this.edgeHighlight) {
                this.scene.remove(this.edgeHighlight);
                this.edgeHighlight.geometry.dispose();
                this.edgeHighlight = null;
            }
            const segments = edge !== null && this.edgeSegments?.get(edge);
            if (segments) {
                const pos = new Float32Array(6 * segments.length);
                segments.forEach((s, i) => pos.set(this.segments.subarray(6 * s, 6 * s + 6), 6 * i));
                this.edgeHighlight = new LineSegments2(new LineSegmentsGeometry().setPositions(pos),
                    this.highlightMaterial);
                this.edgeHighlight.renderOrder = 1;
                this.scene.add(this.edgeHighlight);
            }
            this.highlighted.edge = edge;
        }
        if (vertex !== this.highlighted.vertex) {
            if (this.pointHighlight) {
                this.scene.remove(this.pointHighlight);
                this.pointHighlight.geometry.dispose();
                this.pointHighlight = null;
            }
            const ids = this.asset.arrays.point_id;
            const i = vertex !== null && ids ? ids.indexOf(vertex) : -1;
            if (i >= 0) {
                const g = new BufferGeometry();
                g.setAttribute("position", new BufferAttribute(this.pointPositions.slice(3 * i, 3 * i + 3), 3));
                this.pointHighlight = new Points(g, this.highlightPointMaterial);
                this.pointHighlight.renderOrder = 3;
                this.scene.add(this.pointHighlight);
            }
            this.highlighted.vertex = vertex;
        }
    }

    // What is under the pointer, at ndc (x, y in [-1, 1]) in a panel of the given size in pixels:
    // the triangle (its B-rep face and smallest angle), and the B-rep edge and vertex within a few
    // pixels of the pointer and not behind the triangles.
    pick(camera, ndc, width, height) {
        const a = this.asset.arrays;
        const raycaster = new Raycaster();
        raycaster.setFromCamera(ndc, camera);
        const found = {};
        let depth = Infinity;
        if (this.mesh) {
            const hit = raycaster.intersectObject(this.mesh, false)[0];
            if (hit) {
                const t = hit.faceIndex;
                found.triangle = t;
                if (a.face) found.face = a.face[t];
                if (a.angle) found.angle = a.angle[t] / 100;
                depth = hit.point.clone().applyMatrix4(camera.matrixWorldInverse).z;
            }
        }
        // Screen positions, in pixels, and view depths (negative z) of points.
        const view = camera.matrixWorldInverse, proj = camera.projectionMatrix;
        const p = new Vector3();
        const screen = (array, i) => {
            p.set(array[i], array[i + 1], array[i + 2]).applyMatrix4(view);
            const z = p.z;
            p.applyMatrix4(proj);
            return [(p.x + 1) * 0.5 * width, (1 - p.y) * 0.5 * height, z];
        };
        const mx = (ndc.x + 1) * 0.5 * width, my = (1 - ndc.y) * 0.5 * height;
        // Not behind the surface: its depth (negative) is at least the triangle's, with some slack.
        const slack = Math.max(1e-9, 0.01 * Math.abs(Number.isFinite(depth) ? depth : 1));
        const visible = (z) => !Number.isFinite(depth) || z >= depth - slack;
        if (this.points && a.point_id) {
            let best = 8 * 8;
            for (let i = 0; i < a.points.length; ++i) {
                const [x, y, z] = screen(this.pointPositions, 3 * i);
                const d = (x - mx) ** 2 + (y - my) ** 2;
                if (d < best && z < 0 && visible(z)) {
                    best = d;
                    found.vertex = a.point_id[i];
                }
            }
        }
        if (this.segments && a.line_id) {
            let best = 6 * 6;
            const n = this.segments.length / 6;
            for (let s = 0; s < n; ++s) {
                if (a.line_id[s] < 0) continue;
                const [x0, y0, z0] = screen(this.segments, 6 * s);
                const [x1, y1, z1] = screen(this.segments, 6 * s + 3);
                if (z0 >= 0 || z1 >= 0) continue;
                const dx = x1 - x0, dy = y1 - y0, len = dx * dx + dy * dy;
                const u = len > 0 ? Math.min(1, Math.max(0, ((mx - x0) * dx + (my - y0) * dy) / len)) : 0;
                const d = (x0 + u * dx - mx) ** 2 + (y0 + u * dy - my) ** 2;
                if (d < best && visible(z0 + u * (z1 - z0))) {
                    best = d;
                    found.edge = a.line_id[s];
                }
            }
        }
        return found;
    }
}

// ---------------------------------------------------------------------------------------------
// The element

const STYLE = `
:host { display: block; position: relative; font: 13px/1.4 var(--md-text-font, sans-serif); }
.frame { position: absolute; inset: 0; border-radius: 4px; overflow: hidden;
         background: linear-gradient(#fafbfc, #e9edf1); color: #222; }
:host([theme=dark]) .frame { background: linear-gradient(#2b2f36, #1d2026); color: #ddd; }
:host([capture]) .frame { background: none; }
:host([capture]) .ui, :host([capture]) .message { display: none; }
canvas { position: absolute; inset: 0; display: block; width: 100%; height: 100%; }
.message { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
           color: #666; text-align: center; padding: 1em; }
.panels { position: absolute; inset: 0; display: flex; }
.panel { flex: 1; position: relative; touch-action: none; min-width: 0; }
.panel + .panel { border-left: 1px solid rgba(127, 127, 127, 0.25); }
.label { position: absolute; top: 6px; left: 4px; right: 4px; text-align: center; pointer-events: none;
         color: #555; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
:host([theme=dark]) .label { color: #bbb; }
.readout { position: absolute; top: 26px; left: 4px; right: 4px; text-align: center; pointer-events: none;
           font-size: 12px; font-variant-numeric: tabular-nums; }
.readout span { display: inline-block; max-width: 100%; padding: 1px 6px; border-radius: 3px;
                background: rgba(255, 255, 255, 0.85); }
:host([theme=dark]) .readout span { background: rgba(30, 33, 40, 0.85); }
.readout:empty { display: none; }
.controls { position: absolute; left: 6px; right: 6px; bottom: 6px; display: flex; flex-wrap: wrap;
            gap: 4px 10px; align-items: center; padding: 3px 8px; border-radius: 4px; font-size: 12px;
            background: rgba(255, 255, 255, 0.85); }
:host([theme=dark]) .controls { background: rgba(30, 33, 40, 0.85); }
.controls label { display: inline-flex; gap: 4px; align-items: center; white-space: nowrap; }
.controls select, .controls button { font: inherit; color: inherit; background: transparent;
            border: 1px solid rgba(127, 127, 127, 0.5); border-radius: 3px; padding: 0 4px; }
.controls select option { color: #222; background: #fff; }
.controls button { cursor: pointer; }
.legend { display: inline-flex; gap: 4px; align-items: center; white-space: nowrap; }
.legend[hidden] { display: none; }
.legend .bar { width: 80px; height: 10px; border-radius: 2px;
               background: linear-gradient(to right, ${ANGLE_HEX.join(", ")}); }
.spacer { flex: 1; }
.poster { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }
.poster + .message { display: none; }
`;

const DEFAULT_LABELS = { cad: "CAD", forward: "Forward", remeshed: "Remeshed" };

// The site's color scheme: Material for MkDocs sets data-md-color-scheme="slate" on <body> in
// dark mode.
const darkScheme = () => document.body?.getAttribute("data-md-color-scheme") === "slate";

class BrepViewer extends HTMLElement {
    connectedCallback() {
        if (this.shadowRoot) return;
        const root = this.attachShadow({ mode: "open" });
        const id = this.getAttribute("example");
        // The poster shows every view of the example: not with a views attribute.
        const poster = this.getAttribute("poster")
            || (id && !this.hasAttribute("views")
                ? new URL(`../../gallery/assets/${id}/poster.png`, import.meta.url).href : "");
        root.innerHTML = `<style>${STYLE}</style><div class="frame">
            ${poster ? `<img class="poster" loading="lazy" alt="${this.getAttribute("alt") || ""}" src="${poster}" onerror="this.remove()">` : ""}
            <div class="message">Loading…</div></div>`;
        this.frame = root.querySelector(".frame");
        this.message = root.querySelector(".message");
        this.applyTheme();
        this.themeObserver = new MutationObserver(() => this.applyTheme());
        if (document.body) {
            this.themeObserver.observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
        }
        this.observer = new IntersectionObserver((entries) => {
            for (const e of entries) e.isIntersecting ? this.start() : this.stop();
        }, { rootMargin: "200px" });
        this.observer.observe(this);
    }

    disconnectedCallback() {
        this.observer?.disconnect();
        this.themeObserver?.disconnect();
        this.stop();
    }

    applyTheme() {
        const theme = darkScheme() ? "dark" : "light";
        if (this.getAttribute("theme") === theme) return;
        this.setAttribute("theme", theme);
        for (const p of this.panels || []) p.setTheme(THEMES[theme]);
        this.render();
    }

    // The gallery example this viewer shows (example="<id>"): its manifest, and where its assets are.
    async example() {
        const id = this.getAttribute("example");
        if (!id) throw new Error("no example attribute");
        if (!this.manifest) {
            const base = new URL(`../../gallery/assets/${id}/`, import.meta.url);
            const response = await fetch(new URL("viewer.json", base));
            if (!response.ok) throw new Error(`gallery example ${id}: ${response.status}`);
            this.manifest = { ...(await response.json()), base: base.href };
        }
        return this.manifest;
    }

    async load() {
        const example = await this.example();
        const attr = (name) => this.getAttribute(name) ?? example[name];
        let views = example.views;
        if (this.hasAttribute("views")) {
            const names = this.getAttribute("views").split("|").map((s) => s.trim());
            views = names.map((n) => example.views.find((v) => v.name === n)).filter(Boolean);
        }
        if (!views.length) throw new Error(`no view of ${example.id || "the example"} to show`);
        const labels = this.hasAttribute("labels") ? this.getAttribute("labels").split("|") : [];
        const assets = this.assets || await Promise.all(views.map((v) => fetchAsset(new URL(v.file, example.base).href)));
        this.assets = assets;
        const theme = THEMES[this.getAttribute("theme") || "light"];
        this.panels = assets.map((a, i) => new Panel(a, {
            name: views[i].name, label: labels[i] ?? views[i].label ?? DEFAULT_LABELS[views[i].name] ?? "",
        }, theme));
        if (!this.state) {
            const color = attr("color") || "face";
            const camera = this.getAttribute("camera")?.split(",").map(Number) ?? example.camera;
            this.state = { color, wire: true, edges: true, vertices: true };
            this.view = { camera, zoom: parseFloat(attr("zoom") ?? "1") };
        }
    }

    async start() {
        if (this.renderer || this.starting) return;
        this.starting = true;
        try {
            if (!this.panels) await this.load();
            this.createRenderer();
            this.update();
        } catch (error) {
            this.message.textContent = `Could not load the mesh: ${error.message}. ` +
                "Generate the gallery's assets with docs/tools/build_gallery.py.";
            console.error(error);
        } finally {
            this.starting = false;
        }
    }

    stop() {
        if (!this.renderer) return;
        for (const c of this.controls) c.dispose();
        this.controls = [];
        this.renderer.dispose();
        this.renderer.forceContextLoss();
        this.renderer.domElement.remove();
        this.renderer = null;
        this.resizeObserver.disconnect();
    }

    update() {
        for (const p of this.panels) {
            p.color(this.state.color);
            p.material.uniforms.wire.value = this.state.wire ? 1 : 0;
            if (p.lines) p.lines.visible = this.state.edges;
            if (p.points) p.points.visible = this.state.vertices;
        }
        this.render();
    }

    // The cameras: one for the 3D views, one for the 2D views, each framing its views' boxes.
    cameraGroups() {
        const groups = new Map();
        for (const p of this.panels) {
            if (!groups.has(p.dim)) groups.set(p.dim, { dim: p.dim, panels: [] });
            groups.get(p.dim).panels.push(p);
        }
        for (const g of groups.values()) {
            const boxes = g.panels.map((p) => p.asset.header.bbox);
            const lo = [0, 1, 2].map((k) => Math.min(...boxes.map((b) => b[0][k])));
            const hi = [0, 1, 2].map((k) => Math.max(...boxes.map((b) => b[1][k])));
            g.center = new Vector3().fromArray(lo).add(new Vector3().fromArray(hi)).multiplyScalar(0.5);
            g.extent = new Vector3().fromArray(hi).sub(new Vector3().fromArray(lo));
            g.diagonal = Math.max(1e-12, g.extent.length());
            g.target = g.center.clone();
            // Up to 4000 of the views' vertices, which the camera frames.
            const total = g.panels.reduce((n, p) => n + p.asset.positions.length / 3, 0);
            const stride = Math.max(1, Math.ceil(total / 4000));
            const samples = [];
            for (const p of g.panels) {
                const P = p.asset.positions;
                for (let v = 0; v < P.length / 3; v += stride) samples.push(P[3 * v], P[3 * v + 1], P[3 * v + 2]);
            }
            g.samples = Float32Array.from(samples);
            if (g.dim === 2) {
                g.camera = new OrthographicCamera(-1, 1, 1, -1, -g.diagonal * 10, g.diagonal * 10);
                g.camera.position.copy(g.center).add(new Vector3(0, 0, g.diagonal));
            } else {
                g.camera = new PerspectiveCamera(30, 1, g.diagonal * 0.01, g.diagonal * 20);
                const v = this.view.camera;
                g.direction = (v ? new Vector3().fromArray(v) : new Vector3(1, 0.6, 1.6)).normalize();
            }
            for (const p of g.panels) p.group = g;
        }
        return [...groups.values()];
    }

    createRenderer() {
        if (!this.groups) this.groups = this.cameraGroups();
        this.renderer = new WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: this.hasAttribute("capture") });
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.setScissorTest(true);
        this.frame.prepend(this.renderer.domElement);
        this.message.remove();
        this.frame.querySelector(".poster")?.remove();
        for (const p of this.panels) {
            p.pointMaterial.uniforms.pixelRatio.value = this.renderer.getPixelRatio();
            p.highlightPointMaterial.uniforms.pixelRatio.value = this.renderer.getPixelRatio();
        }
        this.buildUi();
        // One set of controls per view, on its part of the element, moving its group's camera.
        this.controls = this.panels.map((p, i) => {
            const g = p.group;
            const controls = new OrbitControls(g.camera, this.panelElements[i]);
            controls.target = g.target; // shared by the group's controls
            if (g.dim === 2) {
                controls.enableRotate = false;
                controls.zoomToCursor = true;
                controls.mouseButtons.LEFT = MOUSE.PAN;
                controls.touches.ONE = TOUCH.PAN;
            }
            controls.addEventListener("change", () => this.render());
            // Until the reader moves a camera, it keeps framing the meshes as the viewer resizes.
            controls.addEventListener("start", () => { g.moved = true; });
            controls.update();
            return controls;
        });
        this.resizeObserver = new ResizeObserver(() => this.resize());
        this.resizeObserver.observe(this);
        this.resize();
    }

    buildUi() {
        if (this.frame.querySelector(".ui")) {
            // A restart: the same elements, on top of the new canvas.
            return;
        }
        const ui = document.createElement("div");
        ui.className = "ui";
        const panels = document.createElement("div");
        panels.className = "panels";
        panels.innerHTML = this.panels.map((p) => `<div class="panel">
            <div class="label">${p.title()}</div>
            <div class="readout"></div></div>`).join("");
        ui.append(panels);
        this.panelElements = [...panels.querySelectorAll(".panel")];
        this.panelElements.forEach((el, i) => this.hoverEvents(el, i));
        // The wheel zooms once the reader has clicked in the viewer, until the pointer leaves it,
        // or with Ctrl or Cmd held (a trackpad's pinch); otherwise it scrolls the page.
        this.zoomActive = false;
        panels.addEventListener("pointerdown", () => { this.zoomActive = true; }, true);
        panels.addEventListener("wheel", (e) => {
            const zoom = this.zoomActive || e.ctrlKey || e.metaKey;
            for (const c of this.controls || []) c.enableZoom = zoom;
        }, { capture: true, passive: true });
        this.addEventListener("pointerleave", () => { this.zoomActive = false; });

        const any = (f) => this.panels.some(f);
        const hasFaces = any((p) => p.asset.arrays.face && p.asset.arrays.face_color);
        const hasAngles = any((p) => p.asset.arrays.angle);
        const hasLines = any((p) => p.lines);
        const hasPoints = any((p) => p.points);
        const hasTriangles = any((p) => p.mesh);
        if (!hasFaces && this.state.color === "face") this.state.color = "plain";
        if (!hasAngles && this.state.color === "angle") this.state.color = "plain";
        const option = (v, l) => `<option value="${v}" ${this.state.color === v ? "selected" : ""}>${l}</option>`;
        // What the example holds: the B-rep's faces, edges and vertices, as the builder counted
        // them, or by the distinct ids of the views.
        const distinct = (name) => Math.max(0, ...this.panels.map((p) => {
            const a = p.asset.arrays[name];
            return a ? new Set(a.filter((x) => x >= 0)).size : 0;
        }));
        const brep = this.manifest.brep || {};
        const counts = [[brep.faces ?? distinct("face"), "face"], [brep.edges ?? distinct("line_id"), "edge"],
            [brep.vertices ?? distinct("point_id"), "vertex"]]
            .filter(([n]) => n > 0).map(([n, w]) => `${n.toLocaleString("en-US")} ${n === 1 ? w : w === "vertex" ? "vertices" : w + "s"}`);
        const controls = document.createElement("div");
        controls.className = "controls";
        controls.innerHTML = `
            ${hasTriangles ? `<label>Color <select name="color">
                ${hasFaces ? option("face", "By face") : ""}${hasAngles ? option("angle", "Smallest angle") : ""}
                ${option("plain", "Plain")}</select></label>` : ""}
            ${hasTriangles ? `<label><input type="checkbox" name="wire" ${this.state.wire ? "checked" : ""}> Triangles</label>` : ""}
            ${hasLines ? `<label><input type="checkbox" name="edges" checked> Edges</label>` : ""}
            ${hasPoints ? `<label><input type="checkbox" name="vertices" checked> Vertices</label>` : ""}
            <span class="legend face" title="A color per B-rep face; faces that share an edge differ">${counts.join(" · ")}</span>
            ${hasAngles ? `<span class="legend angle" title="Each triangle's smallest angle, linear from 0 to 60 degrees">0°
                <span class="bar"></span> 60°</span>` : ""}
            <span class="spacer"></span>
            <button type="button" name="reset" title="Frame the meshes again">Reset</button>`;
        const legends = () => {
            controls.querySelector(".legend.face")?.toggleAttribute("hidden", this.state.color !== "face" || !counts.length);
            controls.querySelector(".legend.angle")?.toggleAttribute("hidden", this.state.color !== "angle");
        };
        controls.addEventListener("input", (e) => {
            const { name, value, checked } = e.target;
            if (name === "color") this.state.color = value;
            else this.state[name] = checked;
            legends();
            this.update();
        });
        controls.querySelector("[name=reset]").addEventListener("click", () => this.resetView());
        legends();
        ui.append(controls);
        this.frame.append(ui);
    }

    // The readout and highlights of what is under the pointer, once per frame at most.
    hoverEvents(el, index) {
        const readout = el.querySelector(".readout");
        let pending = null;
        el.addEventListener("pointermove", (e) => {
            if (e.buttons || e.pointerType === "touch") return;
            const rect = el.getBoundingClientRect();
            const at = { x: e.clientX - rect.left, y: e.clientY - rect.top, width: rect.width, height: rect.height };
            if (pending) {
                pending.at = at;
                return;
            }
            pending = { at };
            requestAnimationFrame(() => {
                const { at } = pending;
                pending = null;
                this.hover(index, at, readout);
            });
        });
        el.addEventListener("pointerleave", () => {
            pending = null;
            readout.textContent = "";
            this.setHighlight({});
        });
        el.addEventListener("pointerdown", () => {
            readout.textContent = "";
            this.setHighlight({});
        });
    }

    hover(index, at, readout) {
        if (!this.renderer) return;
        const p = this.panels[index];
        const ndc = new Vector2((at.x / at.width) * 2 - 1, 1 - (at.y / at.height) * 2);
        const found = p.pick(p.group.camera, ndc, at.width, at.height);
        const parts = [];
        if (found.vertex !== undefined) parts.push(`vertex ${found.vertex}`);
        if (found.edge !== undefined) parts.push(`edge ${found.edge}`);
        if (found.face !== undefined) parts.push(`face ${found.face}`);
        if (found.triangle !== undefined) parts.push(`triangle ${found.triangle}`);
        if (found.angle !== undefined) parts.push(`smallest angle ${found.angle.toFixed(1)}°`);
        readout.innerHTML = parts.length ? `<span>${parts.join(" · ")}</span>` : "";
        this.setHighlight(found);
    }

    // The hovered face, edge and vertex, in every view.
    setHighlight({ face = null, edge = null, vertex = null }) {
        if (!this.panels) return;
        const key = `${face}/${edge}/${vertex}`;
        if (key === this.highlightKey) return;
        this.highlightKey = key;
        for (const p of this.panels) p.highlight({ face, edge, vertex });
        this.render();
    }

    resetView() {
        for (const g of this.groups) {
            g.moved = false;
            g.target.copy(g.center);
            if (g.dim === 2) {
                g.camera.zoom = 1;
                g.camera.position.copy(g.center).add(new Vector3(0, 0, g.diagonal));
            }
        }
        this.resize();
        for (const c of this.controls) c.update();
    }

    resize() {
        if (!this.renderer) return;
        const { width, height } = this.getBoundingClientRect();
        if (!width || !height) return;
        this.renderer.setSize(width, height, false);
        const aspect = width / this.panels.length / height;
        for (const g of this.groups) {
            if (g.dim === 2) {
                // The box fits the panel both ways.
                const half = Math.max(0.62 * g.extent.y, 0.54 * g.extent.x / aspect) / this.view.zoom;
                g.camera.top = half;
                g.camera.bottom = -half;
                g.camera.left = -half * aspect;
                g.camera.right = half * aspect;
            } else {
                g.camera.aspect = aspect;
                if (!g.moved) this.fit(g, aspect);
            }
            g.camera.updateProjectionMatrix();
        }
        for (const c of this.controls) c.update();
        this.render();
    }

    // Back the camera off along its view direction until the meshes fit the panel both ways,
    // clear of the labels at the top and the controls at the bottom.
    fit(g, aspect) {
        const tv = 0.82 * Math.tan((Math.PI / 180) * 15); // half the vertical field of view
        const th = Math.tan((Math.PI / 180) * 15) * aspect * 0.9;
        const z = g.direction;
        const x = new Vector3(0, 1, 0).cross(z);
        if (x.lengthSq() < 1e-12) x.set(1, 0, 0);
        x.normalize();
        const y = z.clone().cross(x);
        const o = new Vector3();
        let distance = 0;
        for (let i = 0; i < g.samples.length; i += 3) {
            o.fromArray(g.samples, i).sub(g.target);
            const zc = o.dot(z);
            distance = Math.max(distance, zc + Math.abs(o.dot(x)) / th, zc + Math.abs(o.dot(y)) / tv);
        }
        distance = Math.max(distance, 0.05 * g.diagonal) / this.view.zoom;
        g.camera.position.copy(g.target).add(z.clone().multiplyScalar(distance));
        g.camera.lookAt(g.target);
    }

    render() {
        if (!this.renderer) return;
        const { width, height } = this.renderer.domElement.getBoundingClientRect();
        const w = width / this.panels.length;
        this.panels.forEach((p, i) => {
            this.renderer.setViewport(i * w, 0, w, height);
            this.renderer.setScissor(i * w, 0, w, height);
            for (const m of [p.lineMaterial, p.highlightMaterial]) m.resolution.set(w, height);
            this.renderer.render(p.scene, p.group.camera);
        });
        this.setAttribute("rendered", "");
        this.dispatchEvent(new Event("rendered"));
    }
}

customElements.define("brep-viewer", BrepViewer);
