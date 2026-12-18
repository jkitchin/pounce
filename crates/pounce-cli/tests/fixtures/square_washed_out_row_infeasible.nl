g3 1 1 0	# problem square_washed_out_row_infeasible
 3 3 1 0 3 	# vars, constraints, objectives, ranges, eqns
 1 0 0 0 0 0	# nonlinear constrs, objs; ccons: lin, nonlin, nd, nzlb
 0 0	# network constraints: nonlinear, linear
 1 0 0 	# nonlinear vars in constraints, objectives, both
 0 0 0 1	# linear network variables; functions; arith, flags
 0 0 0 0 0 	# discrete variables: binary, integer, nonlinear (b,c,o)
 5 0 	# nonzeros in Jacobian, obj. gradient
 0 0	# max name lengths: constraints, variables
 0 0 0 0 0	# common exprs: b,c,o,c1,o1
C0	# z^2 = 1
o5
v0
n2
C1	# tiny declared right-hand side
n0
C2	# 1e-6 x + 3e-9 z = 0
n0
O0 0
n0
x3	# initial guess
0 1
1 1e-10
2 1e-10
r
4 1
4 -2e-09
4 0
b
2 0
2 0
2 0
k2	# Jacobian column lengths
2
4
J0 1
0 0
J1 2
1 1
2 1
J2 2
0 3e-09
1 1e-06
