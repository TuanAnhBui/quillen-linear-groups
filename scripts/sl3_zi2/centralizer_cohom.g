LoadPackage("HAP");

C4xC4:=AbelianGroup([4,4]);;
gens:=GeneratorsOfGroup(C4xC4);;
a:=gens[1];; b:=gens[2];;
aut12:=GroupHomomorphismByImages(C4xC4, C4xC4, [a, b], [b, a]);;
aut123:=GroupHomomorphismByImages(C4xC4, C4xC4, [a, b], [a^-1*b^-1, a]);;

S3:=Group([(1,2), (1,2,3)]);;
act:=GroupHomomorphismByImages(S3, AutomorphismGroup(C4xC4), [(1,2), (1,2,3)], [aut12, aut123]);;
G_S3:=SemidirectProduct(S3, act, C4xC4);;

C2:=Group([(1,2)]);;
act2:=GroupHomomorphismByImages(C2, AutomorphismGroup(C4xC4), [(1,2)], [aut12]);;
G_C2:=SemidirectProduct(C2, act2, C4xC4);;

R_C2:=ResolutionPrimePowerGroup(G_C2, 8);;
Print("H*(G_C2; F2) dims 0..7: ", List([0..7], n->Cohomology(HomToIntegersModP(R_C2, 2), n)), "\n");
Print("Poincare G_C2: ", PoincareSeries(G_C2), "\n");

Syl2:=SylowSubgroup(G_S3, 2);;
Print("IsomorphicGroups(G_C2, Syl2): ", IsomorphismGroups(G_C2, Syl2) <> fail, "\n");

N16:=First(NormalSubgroups(G_S3), H -> Size(H)=16);;
R_S3:=ResolutionNormalSeries([G_S3, N16, Subgroup(G_S3, [])], 5);;
Print("H*(G_S3; F2) dims 0..4: ", List([0..4], n->Cohomology(HomToIntegersModP(R_S3, 2), n)), "\n");
QUIT;
