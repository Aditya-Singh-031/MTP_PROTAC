# Publication-Grade PyMOL Script for Physical CRL4-Aligned Ternary Complexes (Step 28)
bg_color white
set ray_shadows, 0
set antialias, 2
set cartoon_fancy_helices, 1
set stick_radius, 0.22

# --- Render LEAD_1_PathA_45Q ---
reinitialize
bg_color white
load ../pdb_complexes/ternary_lead1_45Q.pdb, LEAD_1_PathA_45Q
show cartoon, LEAD_1_PathA_45Q and (chain A or chain B)
color marine, LEAD_1_PathA_45Q and chain A
color splitpea, LEAD_1_PathA_45Q and chain B
show sticks, LEAD_1_PathA_45Q and chain L
color tv_orange, LEAD_1_PathA_45Q and chain L
select target_K, LEAD_1_PathA_45Q and chain A and resi 220
show spheres, target_K and name NZ
show sticks, target_K
color tv_red, target_K
pseudoatom E2_Ub_ActiveSite, pos=[66.91, -19.36, 1.47]
show spheres, E2_Ub_ActiveSite
set sphere_scale, 1.6, E2_Ub_ActiveSite
color gold, E2_Ub_ActiveSite
distance Ub_Transfer_Arc, E2_Ub_ActiveSite, target_K and name NZ
set dash_color, crimson
set dash_width, 3.0
zoom LEAD_1_PathA_45Q, 8

# --- Render LEAD_4_PathB_LSmAD ---
reinitialize
bg_color white
load ../pdb_complexes/ternary_lead4_LSmAD.pdb, LEAD_4_PathB_LSmAD
show cartoon, LEAD_4_PathB_LSmAD and (chain A or chain B)
color marine, LEAD_4_PathB_LSmAD and chain A
color splitpea, LEAD_4_PathB_LSmAD and chain B
show sticks, LEAD_4_PathB_LSmAD and chain L
color tv_orange, LEAD_4_PathB_LSmAD and chain L
select target_K, LEAD_4_PathB_LSmAD and chain A and resi 285
show spheres, target_K and name NZ
show sticks, target_K
color tv_red, target_K
pseudoatom E2_Ub_ActiveSite, pos=[-35.39, 7.66, 34.33]
show spheres, E2_Ub_ActiveSite
set sphere_scale, 1.6, E2_Ub_ActiveSite
color gold, E2_Ub_ActiveSite
distance Ub_Transfer_Arc, E2_Ub_ActiveSite, target_K and name NZ
set dash_color, crimson
set dash_width, 3.0
zoom LEAD_4_PathB_LSmAD, 8
