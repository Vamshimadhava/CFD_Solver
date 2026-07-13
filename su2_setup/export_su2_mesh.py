import os
import sys
import numpy as np

# Add parent directory to path so we can import airfoils.mesh and config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from airfoils.mesh import build_mesh
import config as cfg

def export_to_su2(su2_filename="su2_setup/sc20012_wing.su2"):
    print("Generating mesh for SU2 export...")
    # Build the same mesh as in config.py
    xy, z_all, c_all, Nk_wing = build_mesh(
        cfg.DAT_PATH, cfg.NI, cfg.NJ, cfg.NK_WING, cfg.NK_WAKE,
        cfg.C_ROOT, cfg.B, cfg.R_FAR, cfg.WALL_DS,
        cfg.CAP_FRAC, cfg.C_TIP_RATIO, cfg.WAKE_EXTENT,
        cfg.NORMAL_BLEND_FRAC, cfg.WAKE_BLEND_CELLS
    )
    
    Ni, Nj, Nk = cfg.NI, cfg.NJ, cfg.NK
    print(f"Mesh shape: {xy.shape}")
    
    # Vertices: O-grid wraps in i, so xy[Ni, j, k] is duplicate of xy[0, j, k].
    # We merge these duplicates for SU2.
    # Total unique vertices: Ni * (Nj+1) * (Nk+1)
    num_unique_vertices = Ni * (Nj+1) * (Nk+1)
    unique_verts = np.zeros((num_unique_vertices, 3))
    
    def get_vert_id(i, j, k):
        # Wrap i around the periodic seam
        i_wrap = i % Ni
        return i_wrap + Ni * j + Ni * (Nj+1) * k
        
    # print("Building vertex mapping and coordinates...")
    # for k in range(Nk+1):
    #     for j in range(Nj+1):
    #         for i in range(Ni):
    #             v_id = get_vert_id(i, j, k)
    #             unique_verts[v_id] = xy[i, j, k]
    print("Building vertex mapping and coordinates...")
    i_idx = np.arange(Ni)
    j_idx = np.arange(Nj + 1)
    k_idx = np.arange(Nk + 1)
    ii, jj, kk = np.meshgrid(i_idx, j_idx, k_idx, indexing='ij')  # (Ni, Nj+1, Nk+1)
    v_ids = ii + Ni * jj + Ni * (Nj + 1) * kk                      # flat vertex IDs
    unique_verts[v_ids.ravel()] = xy[:Ni, :, :, :].reshape(-1, 3)
    
    # 3D Hexahedral Elements
    # Total elements: Ni * Nj * Nk
    num_elements = Ni * Nj * Nk
    print(f"Total 3D Hexahedral elements: {num_elements}")
    
    # Boundary elements (markers)
    # 1. Airfoil Wall (j=0, k=0..Nk_wing-1) -> Quad faces
    # For cell (i, j=0, k), the inner face has vertices:
    # (i, 0, k), (i, 0, k+1), (i+1, 0, k+1), (i+1, 0, k)
    # Order so the normal points OUTWARD (towards interior, but wait, SU2 expects outward normal from the FLUID domain,
    # which is INWARD into the wall. Wait! For external boundaries, normal points OUT of the fluid domain).
    # Since fluid is at j > 0, the normal out of the fluid domain at j=0 points towards -j (into the wall).
    # Vertices of the face:
    # v0 = (i, 0, k)
    # v1 = (i+1, 0, k)
    # v2 = (i+1, 0, k+1)
    # v3 = (i, 0, k+1)
    # Let's check: cross(v1-v0, v3-v0) points in -j direction?
    # Yes, because v1-v0 is in +i (tangential), v3-v0 is in +k (spanwise).
    # +i (tangential) x +k (spanwise) = -j (inward/into wall) normal. Correct!
    wall_faces = []
    for k in range(cfg.NK_WING):
        for i in range(Ni):
            v0 = get_vert_id(i,   0, k)
            v1 = get_vert_id(i+1, 0, k)
            v2 = get_vert_id(i+1, 0, k+1)
            v3 = get_vert_id(i,   0, k+1)
            wall_faces.append([v0, v1, v2, v3])
            
    # 1.5. Wake Axis (j=0, k=Nk_wing..Nk-1) -> Quad faces
    wake_axis_faces = []
    for k in range(cfg.NK_WING, Nk):
        for i in range(Ni):
            v0 = get_vert_id(i,   0, k)
            v1 = get_vert_id(i+1, 0, k)
            v2 = get_vert_id(i+1, 0, k+1)
            v3 = get_vert_id(i,   0, k+1)
            wake_axis_faces.append([v0, v1, v2, v3])
            
    # 2. Farfield (j=Nj, all i, k) -> Quad faces
    # Outward normal should point in +j direction (out of fluid).
    # v0 = (i, Nj, k)
    # v1 = (i, Nj, k+1)
    # v2 = (i+1, Nj, k+1)
    # v3 = (i+1, Nj, k)
    # +k x +i = +j. Correct!
    farfield_faces = []
    for k in range(Nk):
        for i in range(Ni):
            v0 = get_vert_id(i,   Nj, k)
            v1 = get_vert_id(i,   Nj, k+1)
            v2 = get_vert_id(i+1, Nj, k+1)
            v3 = get_vert_id(i+1, Nj, k)
            farfield_faces.append([v0, v1, v2, v3])
            
    # 3. Root Symmetry (k=0, all i, j) -> Quad faces
    # Outward normal points in -k direction (out of fluid).
    # v0 = (i, j, 0)
    # v1 = (i+1, j, 0)
    # v2 = (i+1, j+1, 0)
    # v3 = (i, j+1, 0)
    # wait, +i x +j = +k. So this points in +k. We want -k.
    # Swap to reverse normal:
    # v0 = (i, j, 0)
    # v1 = (i, j+1, 0)
    # v2 = (i+1, j+1, 0)
    # v3 = (i+1, j, 0)
    # +j x +i = -k. Correct!
    symmetry_faces = []
    for j in range(Nj):
        for i in range(Ni):
            v0 = get_vert_id(i,   j,   0)
            v1 = get_vert_id(i,   j+1, 0)
            v2 = get_vert_id(i+1, j+1, 0)
            v3 = get_vert_id(i+1, j,   0)
            symmetry_faces.append([v0, v1, v2, v3])
            
    # 4. Outflow (k=Nk, all i, j) -> Quad faces
    # Outward normal points in +k direction.
    # v0 = (i, j, Nk)
    # v1 = (i+1, j, Nk)
    # v2 = (i+1, j+1, Nk)
    # v3 = (i, j+1, Nk)
    # +i x +j = +k. Correct!
    outflow_faces = []
    for j in range(Nj):
        for i in range(Ni):
            v0 = get_vert_id(i,   j,   Nk)
            v1 = get_vert_id(i+1, j,   Nk)
            v2 = get_vert_id(i+1, j+1, Nk)
            v3 = get_vert_id(i,   j+1, Nk)
            outflow_faces.append([v0, v1, v2, v3])

    print("Writing SU2 mesh file...")
    os.makedirs(os.path.dirname(su2_filename), exist_ok=True)
    with open(su2_filename, 'w') as f:
        # Number of dimensions
        f.write("NDIME= 3\n")
        
        # Elements section
        f.write(f"NELEM= {num_elements}\n")
        for k in range(Nk):
            for j in range(Nj):
                for i in range(Ni):
                    elem_idx = i + Ni * j + Ni * Nj * k
                    # Hexahedron code is 12 in SU2
                    v0 = get_vert_id(i,   j,   k)
                    v1 = get_vert_id(i+1, j,   k)
                    v2 = get_vert_id(i+1, j+1, k)
                    v3 = get_vert_id(i,   j+1, k)
                    v4 = get_vert_id(i,   j,   k+1)
                    v5 = get_vert_id(i+1, j,   k+1)
                    v6 = get_vert_id(i+1, j+1, k+1)
                    v7 = get_vert_id(i,   j+1, k+1)
                    f.write(f"12 {v0} {v1} {v2} {v3} {v4} {v5} {v6} {v7} {elem_idx}\n")
                    
        # Points section
        f.write(f"NPOIN= {num_unique_vertices}\n")
        for v_id in range(num_unique_vertices):
            x, y, z = unique_verts[v_id]
            f.write(f"{x:.12e} {y:.12e} {z:.12e} {v_id}\n")
            
        # Markers (boundaries) section
        f.write("NMARK= 5\n")
        
        # 1. Wall Airfoil
        f.write("MARKER_TAG= airfoil\n")
        f.write(f"MARKER_ELEMS= {len(wall_faces)}\n")
        for face in wall_faces:
            f.write(f"9 {face[0]} {face[1]} {face[2]} {face[3]}\n")
            
        # 1.5. Wake Axis
        f.write("MARKER_TAG= wake_axis\n")
        f.write(f"MARKER_ELEMS= {len(wake_axis_faces)}\n")
        for face in wake_axis_faces:
            f.write(f"9 {face[0]} {face[1]} {face[2]} {face[3]}\n")
            
        # 2. Farfield
        f.write("MARKER_TAG= farfield\n")
        f.write(f"MARKER_ELEMS= {len(farfield_faces)}\n")
        for face in farfield_faces:
            f.write(f"9 {face[0]} {face[1]} {face[2]} {face[3]}\n")
            
        # 3. Symmetry
        f.write("MARKER_TAG= symmetry\n")
        f.write(f"MARKER_ELEMS= {len(symmetry_faces)}\n")
        for face in symmetry_faces:
            f.write(f"9 {face[0]} {face[1]} {face[2]} {face[3]}\n")
            
        # 4. Outflow
        f.write("MARKER_TAG= outflow\n")
        f.write(f"MARKER_ELEMS= {len(outflow_faces)}\n")
        for face in outflow_faces:
            f.write(f"9 {face[0]} {face[1]} {face[2]} {face[3]}\n")
            
    print(f"Successfully exported {num_unique_vertices} vertices and {num_elements} elements to {su2_filename}")

if __name__ == "__main__":
    export_to_su2()
