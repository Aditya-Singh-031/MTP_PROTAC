bg_color white
set cartoon_fancy_helices, 1
set stick_radius, 0.22
load LEAD_1_PathA_PROTAC_0516_3body.pdb, LEAD_1_PathA
show cartoon, LEAD_1_PathA and (chain A or chain B)
color tv_red, LEAD_1_PathA and chain A
color splitpea, LEAD_1_PathA and chain B
show sticks, LEAD_1_PathA and chain L
color gold, LEAD_1_PathA and chain L
load LEAD_2_PathA_PROTAC_0031_3body.pdb, LEAD_2_PathA
show cartoon, LEAD_2_PathA and (chain A or chain B)
color tv_red, LEAD_2_PathA and chain A
color splitpea, LEAD_2_PathA and chain B
show sticks, LEAD_2_PathA and chain L
color gold, LEAD_2_PathA and chain L
load LEAD_3_PathA_PROTAC_0054_3body.pdb, LEAD_3_PathA
show cartoon, LEAD_3_PathA and (chain A or chain B)
color tv_red, LEAD_3_PathA and chain A
color splitpea, LEAD_3_PathA and chain B
show sticks, LEAD_3_PathA and chain L
color gold, LEAD_3_PathA and chain L
load LEAD_4_PathB_PROTAC_0633_3body.pdb, LEAD_4_PathB
show cartoon, LEAD_4_PathB and (chain A or chain B)
color marine, LEAD_4_PathB and chain A
color splitpea, LEAD_4_PathB and chain B
show sticks, LEAD_4_PathB and chain L
color gold, LEAD_4_PathB and chain L
load LEAD_5_PathB_PROTAC_0753_3body.pdb, LEAD_5_PathB
show cartoon, LEAD_5_PathB and (chain A or chain B)
color marine, LEAD_5_PathB and chain A
color splitpea, LEAD_5_PathB and chain B
show sticks, LEAD_5_PathB and chain L
color gold, LEAD_5_PathB and chain L
disable all
enable LEAD_1_PathA
zoom LEAD_1_PathA, 6
