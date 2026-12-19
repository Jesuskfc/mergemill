namespace Demo

def clamp (lo hi x : Nat) : Nat :=
  max lo (min hi x)

end Demo
