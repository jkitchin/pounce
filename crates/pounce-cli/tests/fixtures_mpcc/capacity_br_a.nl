g3 1 1 0	# problem br_A_root3_base_corner
 37 36 1 0 24 	# vars, constraints, objectives, ranges, eqns
 0 1 12 0 0 0	# nonlinear constrs, objs; ccons: lin, nonlin, nd, nzlb
 0 0	# network constraints: nonlinear, linear
 0 6 0 	# nonlinear vars in constraints, objectives, both
 0 0 0 1	# linear network variables; functions; arith, flags
 0 0 0 0 0 	# discrete variables: binary, integer, nonlinear (b,c,o)
 75 7 	# nonzeros in Jacobian, obj. gradient
 12 12	# max name lengths: constraints, variables
 0 0 0 0 0	# common exprs: b,c,o,c1,o1
C0	#stage[0,0]
n0
C1	#stage[0,1]
n0
C2	#stage[0,2]
n0
C3	#stage[1,0]
n0
C4	#stage[1,1]
n0
C5	#stage[1,2]
n0
C6	#cap[0,0]
n0
C7	#cap[0,1]
n0
C8	#cap[0,2]
n0
C9	#cap[1,0]
n0
C10	#cap[1,1]
n0
C11	#cap[1,2]
n0
C12	#cc_y[0,0].c
n0
C13	#cc_y[0,0].bc
n0
C14	#cc_y[0,1].c
n0
C15	#cc_y[0,1].bc
n0
C16	#cc_y[0,2].c
n0
C17	#cc_y[0,2].bc
n0
C18	#cc_y[1,0].c
n0
C19	#cc_y[1,0].bc
n0
C20	#cc_y[1,1].c
n0
C21	#cc_y[1,1].bc
n0
C22	#cc_y[1,2].c
n0
C23	#cc_y[1,2].bc
n0
C24	#cc_l[0,0].c
n0
C25	#cc_l[0,0].bc
n0
C26	#cc_l[0,1].c
n0
C27	#cc_l[0,1].bc
n0
C28	#cc_l[0,2].c
n0
C29	#cc_l[0,2].bc
n0
C30	#cc_l[1,0].c
n0
C31	#cc_l[1,0].bc
n0
C32	#cc_l[1,1].c
n0
C33	#cc_l[1,1].bc
n0
C34	#cc_l[1,2].c
n0
C35	#cc_l[1,2].bc
n0
O0 0	#obj
o54	# sumlist
3	# (n)
o2	#*
o54	# sumlist
3	# (n)
v3	#z[4]
v0	#z[1]
n-19.0
v3	#z[4]
o2	#*
o54	# sumlist
3	# (n)
v4	#z[5]
v1	#z[2]
n-14.0
v4	#z[5]
o2	#*
o54	# sumlist
3	# (n)
v5	#z[6]
v2	#z[3]
n-9.0
v5	#z[6]
x25	# initial guess
0 7.500000000000007	#z[1]
1 5.9999999999999964	#z[2]
2 3.4999999999999987	#z[3]
3 2.7859986571134665e-16	#z[4]
4 -2.466297715609203e-15	#z[5]
5 -7.846210965169579e-16	#z[6]
6 0.0	#z[0]
7 1.9999999999999858	#z[7]
8 0.0	#z[8]
9 0.0	#z[9]
10 11.499999999999993	#z[10]
11 8.000000000000009	#z[11]
12 5.5000000000000036	#z[12]
13 0.0	#z[13]
14 0.0	#z[14]
15 0.0	#z[15]
16 0.0	#z[16]
17 0.0	#z[17]
18 0.0	#z[18]
19 0.0	#z[19]
20 1.5000000000000036	#z[20]
21 4.000000000000002	#z[21]
22 0.0	#z[22]
23 2.466297715609203e-15	#z[23]
24 7.846210965169579e-16	#z[24]
r	#36 ranges (rhs's)
4 -17.0	#stage[0,0]
4 -12.0	#stage[0,1]
4 -7.0	#stage[0,2]
4 -19.0	#stage[1,0]
4 -14.0	#stage[1,1]
4 -9.0	#stage[1,2]
4 7.5	#cap[0,0]
4 7.5	#cap[0,1]
4 7.5	#cap[0,2]
4 0	#cap[1,0]
4 0	#cap[1,1]
4 0	#cap[1,2]
5 1 14	#cc_y[0,0].c
4 0	#cc_y[0,0].bc
5 1 15	#cc_y[0,1].c
4 0	#cc_y[0,1].bc
5 1 16	#cc_y[0,2].c
4 0	#cc_y[0,2].bc
5 1 17	#cc_y[1,0].c
4 0	#cc_y[1,0].bc
5 1 18	#cc_y[1,1].c
4 0	#cc_y[1,1].bc
5 1 19	#cc_y[1,2].c
4 0	#cc_y[1,2].bc
5 1 20	#cc_l[0,0].c
4 0	#cc_l[0,0].bc
5 1 21	#cc_l[0,1].c
4 0	#cc_l[0,1].bc
5 1 22	#cc_l[0,2].c
4 0	#cc_l[0,2].bc
5 1 23	#cc_l[1,0].c
4 0	#cc_l[1,0].bc
5 1 24	#cc_l[1,1].c
4 0	#cc_l[1,1].bc
5 1 25	#cc_l[1,2].c
4 0	#cc_l[1,2].bc
b	#37 bounds (on variables)
2 0.0	#z[1]
2 0.0	#z[2]
2 0.0	#z[3]
2 0.0	#z[4]
2 0.0	#z[5]
2 0.0	#z[6]
2 0.0	#z[0]
2 0.0	#z[7]
2 0.0	#z[8]
2 0.0	#z[9]
2 0.0	#z[10]
2 0.0	#z[11]
2 0.0	#z[12]
2 0.0	#z[13]
2 0.0	#z[14]
2 0.0	#z[15]
2 0.0	#z[16]
2 0.0	#z[17]
2 0.0	#z[18]
2 0.0	#z[19]
2 0.0	#z[20]
2 0.0	#z[21]
2 0.0	#z[22]
2 0.0	#z[23]
2 0.0	#z[24]
3	#cc_y[0,0].bv
3	#cc_y[0,1].bv
3	#cc_y[0,2].bv
3	#cc_y[1,0].bv
3	#cc_y[1,1].bv
3	#cc_y[1,2].bv
3	#cc_l[0,0].bv
3	#cc_l[0,1].bv
3	#cc_l[0,2].bv
3	#cc_l[1,0].bv
3	#cc_l[1,1].bv
3	#cc_l[1,2].bv
k36	#intermediate Jacobian column lengths
4
8
12
16
20
24
27
29
31
33
35
37
39
40
41
42
43
44
45
46
47
48
49
50
51
53
55
57
59
61
63
65
67
69
71
73
J0 4	#stage[0,0]
0 -2.0
3 -1
7 -1
13 1
J1 4	#stage[0,1]
1 -2.0
4 -1
8 -1
14 1
J2 4	#stage[0,2]
2 -2.0
5 -1
9 -1
15 1
J3 4	#stage[1,0]
0 -1
3 -2.0
10 -1
16 1
J4 4	#stage[1,1]
1 -1
4 -2.0
11 -1
17 1
J5 4	#stage[1,2]
2 -1
5 -2.0
12 -1
18 1
J6 2	#cap[0,0]
0 1
19 1
J7 2	#cap[0,1]
1 1
20 1
J8 2	#cap[0,2]
2 1
21 1
J9 3	#cap[1,0]
3 1
6 -1
22 1
J10 3	#cap[1,1]
4 1
6 -1
23 1
J11 3	#cap[1,2]
5 1
6 -1
24 1
J12 1	#cc_y[0,0].c
25 1
J13 2	#cc_y[0,0].bc
0 -1
25 1
J14 1	#cc_y[0,1].c
26 1
J15 2	#cc_y[0,1].bc
1 -1
26 1
J16 1	#cc_y[0,2].c
27 1
J17 2	#cc_y[0,2].bc
2 -1
27 1
J18 1	#cc_y[1,0].c
28 1
J19 2	#cc_y[1,0].bc
3 -1
28 1
J20 1	#cc_y[1,1].c
29 1
J21 2	#cc_y[1,1].bc
4 -1
29 1
J22 1	#cc_y[1,2].c
30 1
J23 2	#cc_y[1,2].bc
5 -1
30 1
J24 1	#cc_l[0,0].c
31 1
J25 2	#cc_l[0,0].bc
7 -1
31 1
J26 1	#cc_l[0,1].c
32 1
J27 2	#cc_l[0,1].bc
8 -1
32 1
J28 1	#cc_l[0,2].c
33 1
J29 2	#cc_l[0,2].bc
9 -1
33 1
J30 1	#cc_l[1,0].c
34 1
J31 2	#cc_l[1,0].bc
10 -1
34 1
J32 1	#cc_l[1,1].c
35 1
J33 2	#cc_l[1,1].bc
11 -1
35 1
J34 1	#cc_l[1,2].c
36 1
J35 2	#cc_l[1,2].bc
12 -1
36 1
G0 7	#obj
0 0
1 0
2 0
3 0
4 0
5 0
6 7.0
