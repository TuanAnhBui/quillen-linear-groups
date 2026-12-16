LoadPackage("HAP");
Read("./legacy/gap/various.gi");
Read("./legacy/gap/inducemap.gi");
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

CollectE2Classes:=function(R, name)
    local N, n, i, S, E2List, c2_reps, v4_reps, e, g, H, found, r, mats, M;
    N:=0; while R!.dimension(N)>0 do N:=N+1; od; N:=N-1;
    c2_reps:=[];
    v4_reps:=[];
    for n in [0..N] do
        for i in [1..R!.dimension(n)] do
            S:=R!.stabilizer(n,i);
            if Size(S) mod 2 = 0 then
                for e in Elements(S) do
                    if Order(e) = 2 then
                        found:=false;
                        for r in c2_reps do
                            if IsConjugate(S, e, r) then found:=true; break; fi;
                        od;
                        if not found then Add(c2_reps, e); fi;
                    fi;
                od;
                # Also check C2 x C2 subgroups in S
                for H in Filtered(List(ConjugacyClassesSubgroups(S), Representative), h -> Size(h)=4 and IsElementaryAbelian(h)) do
                    Add(v4_reps, [n, i, GeneratorsOfGroup(H)]);
                od;
            fi;
        od;
    od;
    Print("=== ", name, " ===\n");
    Print("  Raw C2 reps from stabilizers: ", Length(c2_reps), "\n");
    Print("  Raw V4 (C2xC2) reps from stabilizers: ", Length(v4_reps), "\n");
    # Deduplicate C2 reps by 3x3 trace/eigenvalues or actual matrix
    mats:=SSortedList(c2_reps);
    Print("  Distinct C2 matrices: ", Length(mats), "\n");
end;

C:=LoadGcomplexFromFile("./data/sl3_zi2/SL3ON");;
T0:=GetTorsionSubcomplex_alt(C, 2);;
CollectE2Classes(T0, "Gamma0 (SL3Z[i])");

eq:=InducedMapFromComplexOfFiniteIndexSubgroup(C,reps1,IsInG1);;
T1:=GetTorsionSubcomplex_alt(eq!.source, 2);;
CollectE2Classes(T1, "Gamma1");

eq2:=InducedMapFromComplexOfFiniteIndexSubgroup(eq!.source,reps2,IsInG2);;
T2:=GetTorsionSubcomplex_alt(eq2!.source, 2);;
CollectE2Classes(T2, "Gamma2");
QUIT;
