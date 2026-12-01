g3 1 1 0	# problem issue_1277_parallel_rows
 2 2 1 0 2 	# vars, constraints, objectives, ranges, eqns
 0 1 0 0 0 0	# nonlinear constrs, objs; ccons: lin, nonlin, nd, nzlb
 0 0	# network constraints: nonlinear, linear
 0 2 0 	# nonlinear vars in constraints, objectives, both
 0 0 0 1	# linear network variables; functions; arith, flags
 0 0 0 0 0 	# discrete variables: binary, integer, nonlinear (b,c,o)
 4 2 	# nonzeros in Jacobian, obj. gradient
 0 0	# max name lengths: constraints, variables
 0 0 0 0 0	# common exprs: b,c,o,c1,o1
C0	#x0 + x1 = 1
n0
C1	#x0 + x1 = 2
n0
O0 0	#(x0-1)^2 + x1^2 + 0.1*x0^3
o0
o0
o5
o0
v0
n-1
n2
o5
v1
n2
o2
n0.1
o5
v0
n3
x2	# initial guess
0 0.5
1 0.2
r	# rhs
4 1
4 2
b	# bounds
0 -10 10
0 -10 10
k1
2
J0 2
0 1
1 1
J1 2
0 1
1 1
G0 2
0 0
1 0
