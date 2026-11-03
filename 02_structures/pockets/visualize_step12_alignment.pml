load C:\Users\adity/MTP_ATXN2_PROTAC\02_structures\pdb_raw\ATXN2_LSm_LSmAD_WT.pdb, ATXN2_LSmAD
load C:\Users\adity/MTP_ATXN2_PROTAC\02_structures\pdb_raw\CTRL_ATXN2L_LSm_LSmAD.pdb, ATXN2L_OffTarget
align ATXN2L_OffTarget, ATXN2_LSmAD
color marine, ATXN2_LSmAD
color gray70, ATXN2L_OffTarget
select atxn2_unique_hotspots, ATXN2_LSmAD and resi 363+371+379+380+381+383+400
show sticks, atxn2_unique_hotspots
color tv_red, atxn2_unique_hotspots
zoom ATXN2_LSmAD
