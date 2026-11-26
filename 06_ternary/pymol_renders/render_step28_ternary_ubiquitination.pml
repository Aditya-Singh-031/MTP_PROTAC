# Publication-Grade PyMOL Ray-Tracing Script for Top Ternary Complexes (Module 6 Step 28)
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
select target_K, LEAD_1_PathA_45Q and chain A and resi 221
show spheres, target_K and name NZ
show sticks, target_K
color tv_red, target_K
pseudoatom E2_Ub_ActiveSite, pos=[-27.01, 16.37, -4.7]
show spheres, E2_Ub_ActiveSite
set sphere_scale, 1.4, E2_Ub_ActiveSite
color gold, E2_Ub_ActiveSite
distance Ub_Transfer_Arc, E2_Ub_ActiveSite, target_K and name NZ
set dash_color, crimson
set dash_width, 3.0
zoom LEAD_1_PathA_45Q, 8
# Uncomment below inside PyMOL GUI to export 2400x1800 ray-traced PNG:
# ray 2400, 1800
# png LEAD_1_PathA_45Q_ubiquitination_render.png, dpi=300

# --- Render LEAD_4_PathB_LSmAD ---
reinitialize
bg_color white
load ../pdb_complexes/ternary_lead4_LSmAD.pdb, LEAD_4_PathB_LSmAD
show cartoon, LEAD_4_PathB_LSmAD and (chain A or chain B)
color marine, LEAD_4_PathB_LSmAD and chain A
color splitpea, LEAD_4_PathB_LSmAD and chain B
show sticks, LEAD_4_PathB_LSmAD and chain L
color tv_orange, LEAD_4_PathB_LSmAD and chain L
select target_K, LEAD_4_PathB_LSmAD and chain A and resi 341
show spheres, target_K and name NZ
show sticks, target_K
color tv_red, target_K
pseudoatom E2_Ub_ActiveSite, pos=[-33.76, -4.31, 21.01]
show spheres, E2_Ub_ActiveSite
set sphere_scale, 1.4, E2_Ub_ActiveSite
color gold, E2_Ub_ActiveSite
distance Ub_Transfer_Arc, E2_Ub_ActiveSite, target_K and name NZ
set dash_color, crimson
set dash_width, 3.0
zoom LEAD_4_PathB_LSmAD, 8
# Uncomment below inside PyMOL GUI to export 2400x1800 ray-traced PNG:
# ray 2400, 1800
# png LEAD_4_PathB_LSmAD_ubiquitination_render.png, dpi=300
