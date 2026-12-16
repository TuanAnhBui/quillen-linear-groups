LoadPackage("HAP");
Read("./legacy/gap/various.gi");
Read("./legacy/gap/inducemap.gi");
Read("./legacy/gap/latex.gi");
Read("./legacy/gap/cohomology.gi");

LoadGcomplexFromFile:=function(filepath)
    local C, G, StabilizerGroups, Stabilizer, lnth, dims, Dimension,
          Boundary, boundaryList, Elts, RotSubGroups, Action, ActionRecord,
          TransMat, n, k, s, BI, SGN, tmp, LstEl, id, r, u, H, abk, ans;

    Read(filepath);
    if HAP_GCOMPLEX_SETUP[1] then
        TransMat:=function(x); return x^-1; end;
    else
        TransMat:=function(x); return x; end;
    fi;

    C:=StructuralCopy(HAP_GCOMPLEX_LIST);
    lnth:=Length(C)-1;
    dims:=List([1..lnth+1], n->Length(C[n]));
    Dimension:=function(n); if n>lnth then return 0; fi; return dims[n+1]; end;

    Elts:=[Identity(C[1][1].TheMatrixStab)];
    StabilizerGroups:=[];
    RotSubGroups:=[];
    boundaryList:=[];

    for n in [1..lnth+1] do
        boundaryList[n]:=[];
        StabilizerGroups[n]:=[];
        RotSubGroups[n]:=[];
        for k in [1..Dimension(n-1)] do
            if IsFinite(C[n][k].TheMatrixStab) then
                Append(Elts, Elements(C[n][k].TheMatrixStab));
            else
                Append(Elts, GeneratorsOfGroup(C[n][k].TheMatrixStab));
            fi;
            Add(StabilizerGroups[n], C[n][k].TheMatrixStab);
            Add(RotSubGroups[n], C[n][k].TheRotSubgroup);
        od;
    od;

    Elts:=SSortedList(Elts);

    for n in [1..lnth+1] do
        boundaryList[n]:=[];
        for k in [1..Dimension(n-1)] do
            tmp:=C[n][k].BoundaryImage;
            BI:=tmp.ListIFace;
            SGN:=tmp.ListSign;
            LstEl:=List(tmp.ListElt, w->TransMat(w));
            Append(Elts, Difference(LstEl, Elts));
            for s in [1..Length(BI)] do
                BI[s]:=[SGN[s]*BI[s], Position(Elts, LstEl[s])];
            od;
            Add(boundaryList[n], BI);
        od;
    od;

    ActionRecord:=[];
    for n in [1..lnth+1] do
        ActionRecord[n]:=[];
        for k in [1..Dimension(n-1)] do
            ActionRecord[n][k]:=[];
        od;
    od;

    G:=Group(Elts);
    SetName(G, "matrix group");

    Boundary:=function(n,k);
        if k>0 then return boundaryList[n+1][k];
        else return NegateWord(boundaryList[n+1][-k]);
        fi;
    end;

    Stabilizer:=function(n,k); return StabilizerGroups[n+1][k]; end;

    Action:=function(n,k,g)
        local id, r, u, H, abk, ans;
        abk:=AbsInt(k);
        if not IsBound(ActionRecord[n+1][abk][g]) then
            H:=StabilizerGroups[n+1][abk];
            if Order(H)=infinity then
                ActionRecord[n+1][abk][g]:=1;
            else
                id:=CanonicalRightCosetElement(H, Identity(H));
                r:=CanonicalRightCosetElement(H, Elts[g]^-1);
                r:=id^-1*r;
                u:=r*Elts[g];
                if u in RotSubGroups[n+1][abk] then ans:=1; else ans:=-1; fi;
                ActionRecord[n+1][abk][g]:=ans;
            fi;
        fi;
        return ActionRecord[n+1][abk][g];
    end;

    return Objectify(HapNonFreeResolution,
        rec(
            dimension:=Dimension,
            boundary:=Boundary,
            homotopy:=fail,
            elts:=Elts,
            group:=G,
            stabilizer:=Stabilizer,
            action:=Action,
            properties:=[
                ["length", Maximum(1000, lnth)],
                ["characteristic", 0],
                ["type", "resolution"],
                ["reduced", true]
            ]
        ));
end;

IsInGamma1:=function(x,prime)
    if not EuclideanRemainder(x[1][1]-1,prime)=0 then return false;fi;
    if not EuclideanRemainder(x[2][1],prime)=0 then return false;fi;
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

Print("Loading SL3ON...\n");
C:=LoadGcomplexFromFile("./data/sl3_zi2/SL3ON");;
Print("C dims: ", List([0..6], i->C!.dimension(i)), " at ", Runtime(), " ms\n");

Print("Inducing Gamma1 -> Gamma0...\n");
eq:=InducedMapFromComplexOfFiniteIndexSubgroup(C,reps1,IsInG1);;
Print("eq done at ", Runtime(), " ms\n");
T:=ChainMapOfTorsionSubcomplexes(eq,2);;
Print("T done at ", Runtime(), " ms\n");
Print("T source (Gamma1 Xs) dims: ", List([0..6], i->T!.source!.dimension(i)), "\n");
Print("T target (Gamma0 Xs) dims: ", List([0..6], i->T!.target!.dimension(i)), "\n");

Print("Running ModPCellularCohomologyWithSage(T, 2, 2)...\n");
M:=ModPCellularCohomologyWithSage(T,2,2);;
Print("Smoke test result M:\n", M, "\n");
QUIT;
