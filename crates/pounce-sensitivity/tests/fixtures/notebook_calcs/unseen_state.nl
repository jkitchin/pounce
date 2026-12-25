g3 1 1 0	# problem unknown
 3 2 1 0 2 	# vars, constraints, objectives, ranges, eqns
 1 1 0 0 0 0	# nonlinear constrs, objs; ccons: lin, nonlin, nd, nzlb
 0 0	# network constraints: nonlinear, linear
 1 3 0 	# nonlinear vars in constraints, objectives, both
 0 0 0 1	# linear network variables; functions; arith, flags
 0 0 0 0 0 	# discrete variables: binary, integer, nonlinear (b,c,o)
 3 2 	# nonzeros in Jacobian, obj. gradient
 5 1	# max name lengths: constraints, variables
 0 0 0 0 0	# common exprs: b,c,o,c1,o1
C0	#state
o5	#^
v0	#u
n3
C1	#pin_p
n0
O0 0	#obj
o0	#+
o5	#^
o0	#+
v1	#x
o2	#*
n-1
v2	#p
n2
o2	#*
n0.2
o44	#exp
o2	#*
n0.5
v1	#x
x3	# initial guess
0 1.0	#u
1 1.0	#x
2 1.0	#p
r	#2 ranges (rhs's)
4 0.0	#state
4 1.0	#pin_p
b	#3 bounds (on variables)
3	#u
3	#x
3	#p
k2	#intermediate Jacobian column lengths
1
1
J0 2	#state
0 0
2 -1
J1 1	#pin_p
2 1
G0 2	#obj
1 0
2 0
