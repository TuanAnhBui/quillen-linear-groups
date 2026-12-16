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
IsInGamma1P:=function(x,prime)
    if not EuclideanRemainder(x[3][3]-1,prime)=0 then return false;fi;
    if not EuclideanRemainder(x[3][2],prime)=0 then return false;fi;
    if not EuclideanRemainder(x[3][1],prime)=0 then return false;fi;
    return true;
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

reps1P:=[
    IdentityMat(3),
    [[1,0,0],[0,1,0],[0,1,1]],
    [[1,0,0],[0,1,0],[1,1,1]],
    [[1,0,0],[0,1,0],[1,0,1]],
    [[0,0,1],[1,0,0],[0,1,0]],
    [[0,0,1],[1,0,0],[1,1,0]],
    [[0,1,0],[0,0,1],[1,0,0]]
];;
reps1P:=List(reps1P,w->matrixEmbedding(w,1));
IsInG1P:=function(x); return IsInGamma1P(invertMatrixEmbedding(x,1),E(4)+1);end;

reps2:=[
    IdentityMat(3)^-1,
    [[1,0,0],[0,0,-1],[0,1,0]]^-1,
    [[1,0,0],[0,1,0],[0,1,1]]^-1
];;
reps2:=List(reps2,w->matrixEmbedding(w,1));
IsInG2:=function(x); return IsInGamma2(invertMatrixEmbedding(x,1),E(4)+1);end;

Print("Loading SL3ON...\n");
C:=LoadGcomplexFromFile("./data/sl3_zi2/SL3ON");;

# 1. Export Conj (G0_G1_Conj)
Print("Inducing Gamma1_Conj -> Gamma0 at ", Runtime(), " ms...\n");
eq_conj:=InducedMapFromComplexOfFiniteIndexSubgroup(C,reps1P,IsInG1P);;
Print("Exporting ZZ matrices for Conj (deg 0..4) at ", Runtime(), " ms...\n");
IntegralCellularCohomologyWithSage(eq_conj, 5);;
Exec("mkdir -p ./tmp_int_conj && mv ./tmp/*.sage ./tmp_int_conj/");

# 2. Export G1_G2
Print("Inducing Gamma1 -> Gamma0 at ", Runtime(), " ms...\n");
eq:=InducedMapFromComplexOfFiniteIndexSubgroup(C,reps1,IsInG1);;
Print("Inducing Gamma2 -> Gamma1 at ", Runtime(), " ms...\n");
eq2:=InducedMapFromComplexOfFiniteIndexSubgroup(eq!.source,reps2,IsInG2);;
Print("Exporting ZZ matrices for G1_G2 (deg 0..4) at ", Runtime(), " ms...\n");
IntegralCellularCohomologyWithSage(eq2, 5);;
Exec("mkdir -p ./tmp_int_g1g2 && mv ./tmp/*.sage ./tmp_int_g1g2/");
Print("All ZZ exports done at ", Runtime(), " ms\n");
QUIT;
