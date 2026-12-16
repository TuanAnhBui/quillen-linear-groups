LoadPackage("HAP");
C4xC4:=AbelianGroup([4,4]);;
a:=GeneratorsOfGroup(C4xC4)[1];; b:=GeneratorsOfGroup(C4xC4)[2];;
aut12:=GroupHomomorphismByImages(C4xC4, C4xC4, [a, b], [b, a]);;
aut123:=GroupHomomorphismByImages(C4xC4, C4xC4, [a, b], [a^-1*b^-1, a]);;
S3:=Group([(1,2), (1,2,3)]);;
act:=GroupHomomorphismByImages(S3, AutomorphismGroup(C4xC4), [(1,2), (1,2,3)], [aut12, aut123]);;
G_S3:=SemidirectProduct(S3, act, C4xC4);;
N16:=First(NormalSubgroups(G_S3), H -> Size(H)=16);;
R:=ResolutionNormalSeries([G_S3, N16, Subgroup(G_S3, [])], 6);;
proj:=Projection(G_S3);;

# Left action of S3 on F2^2: (p * q) . v = p . (q . v)
# Since GAP multiplies permutations left-to-right: (p1*p2) means first p1 then p2.
# So for left action, we use S3Mat(p^-1) or transpose!
S3LeftMat:=function(p)
    if p=() then return [[1,0],[0,1]]*One(GF(2));
    elif p=(1,2) then return [[0,1],[1,0]]*One(GF(2));
    elif p=(1,2,3) then return [[0,1],[1,1]]*One(GF(2));
    elif p=(1,3,2) then return [[1,1],[1,0]]*One(GF(2));
    elif p=(2,3) then return [[1,1],[0,1]]*One(GF(2));
    elif p=(1,3) then return [[1,0],[1,1]]*One(GF(2));
    fi;
end;;

CoMat:=function(n)
    local d_n, d_np1, M, i, x, j, gmat, r, c;
    d_n:=R!.dimension(n);
    d_np1:=R!.dimension(n+1);
    M:=NullMat(2*d_n, 2*d_np1, GF(2));
    for i in [1..d_np1] do
        for x in R!.boundary(n+1, i) do
            j:=AbsInt(x[1]);
            gmat:=S3LeftMat(Image(proj, R!.elts[x[2]])^-1);
            for r in [1..2] do
                for c in [1..2] do
                    M[2*(j-1)+c][2*(i-1)+r]:=M[2*(j-1)+c][2*(i-1)+r] + gmat[r][c];
                od;
            od;
        od;
    od;
    return M;
end;;

mats:=List([0..4], n -> CoMat(n));;
Print("Check d^2=0: ", ForAll([1..4], k -> IsZero(mats[k]*mats[k+1])), "\n");
ranks:=List(mats, RankMat);;
dims:=List([0..5], n -> 2*R!.dimension(n));;
Print("dims(Hom): ", dims, "\n");
Print("ranks(d^n): ", ranks, "\n");
Print("H*(G_S3; F2^2) dims 0..4: ", Concatenation([dims[1]-ranks[1]], List([1..4], n->dims[n+1]-ranks[n+1]-ranks[n])), "\n");
QUIT;
