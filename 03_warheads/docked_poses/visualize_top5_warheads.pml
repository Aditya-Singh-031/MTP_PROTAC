load ../../02_structures/pdb_sampled/ATXN2_Nterm_45Q_sampled.pdb, ATXN2_45Q
load top5_pathwayA_docked_45Q.sdf, Top5_PathwayA_Warheads
load ../../02_structures/pdb_sampled/ATXN2_LSm_LSmAD_WT_sampled.pdb, ATXN2_LSmAD
load top5_pathwayB_docked_LSmAD.sdf, Top5_PathwayB_Warheads
hide everything
show cartoon, ATXN2_45Q ATXN2_LSmAD
color slate, ATXN2_45Q
color marine, ATXN2_LSmAD
show sticks, Top5_PathwayA_Warheads Top5_PathwayB_Warheads
color tv_yellow, Top5_PathwayA_Warheads
color tv_orange, Top5_PathwayB_Warheads
set all_states, off
zoom Top5_PathwayA_Warheads, 12
