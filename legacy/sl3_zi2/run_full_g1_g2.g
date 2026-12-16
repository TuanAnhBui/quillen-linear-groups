LoadPackage("HAP");
Read("./legacy/gap/various.gi");
Read("./legacy/gap/inducemap.gi");
Read("./legacy/gap/latex.gi");
Read("./legacy/gap/cohomology.gi");
Read("./legacy/gap/loader.gi");

IsInGamma1:=function(x,prime)
    if not EuclideanRemainder(x[1][1]-1,prime)=0 then return false;fi;
    if not EuclideanRemainder(x[2][1],prime)=0 then return false;fi;
    if not EuclideanRemainder(x[3][1],prime)=0 then return false;fi;
    return true;
end;
IsInGamma2:=function(x,prime)
    return IsInGamma1(x,prime) and (EuclideanRemainder(x[3][2],prime)=0);
end;

reps1:=[
    IdentityMat(3)^-1,
    [[1,0,0],[1,1,0],[0,0,1]]^-1,
    [[1,0,0],[1,1,0],[1,0,1]]^-1,
    [[1,0,0],[0,1,0],[1,0,1]]^-1,
    [[0,0,1],[1,0,0],[0,1,0]]^-1,
    [[0,0,1],[1,0,0],[1,1,0]]^-1,
    [[0,1,0],[0,0,1],[1,0,0]]^-1
];;
reps1:=List(reps1,w->matrixEmbedding(w,1));
IsInG1:=function(x); return IsInGamma1(invertMatrixEmbedding(x,1),E(4)+1);end;

reps2:=[
    IdentityMat(3)^-1,
    [[1,0,0],[0,0,-1],[0,1,0]]^-1,
    [[1,0,0],[0,1,0],[0,1,1]]^-1
];;
reps2:=List(reps2,w->matrixEmbedding(w,1));
IsInG2:=function(x); return IsInGamma2(invertMatrixEmbedding(x,1),E(4)+1);end;

Print("Loading SL3ON...\n");
C:=LoadGcomplexFromFile("./data/sl3_zi2/SL3ON");;
Print("Inducing Gamma1 -> Gamma0 at ", Runtime(), " ms...\n");
eq:=InducedMapFromComplexOfFiniteIndexSubgroup(C,reps1,IsInG1);;
Print("Inducing Gamma2 -> Gamma1 at ", Runtime(), " ms...\n");
eq2:=InducedMapFromComplexOfFiniteIndexSubgroup(eq!.source,reps2,IsInG2);;
Print("Running ModPCellularCohomologyWithSage(eq2, 2, 6) at ", Runtime(), " ms...\n");
M:=ModPCellularCohomologyWithSage(eq2,2,6);;
Print("FullG1_G2 M:\n", M, "\nDone at ", Runtime(), " ms\n");
QUIT;
