

subroutine selectedrealkind(p, r, res)
  implicit none
  
  integer, intent(in) :: p, r
  !f2py integer :: r=0
  integer, intent(out) :: res
  res = selected_real_kind(p, r)

end subroutine

subroutine selectedintkind(p, res)
  implicit none

  integer, intent(in) :: p
  integer, intent(out) :: res
  res = selected_int_kind(p)

end subroutine
subroutine kinds(a2, a6, a15, c6, s15)
  real(kind=selected_real_kind(2)), intent(out) :: a2(2)
  real(kind=selected_real_kind(6)), intent(out) :: a6(2)
  real(kind=selected_real_kind(15)), intent(out) :: a15(2)
  complex(kind=selected_real_kind(6)), intent(out) :: c6(2)
  real(kind=selected_real_kind(15)), intent(out) :: s15
  a2 = 1.5
  a6 = 1.5
  a15(1) = 1.5
  c6 = (1.5, -1.5)
  s15 = 1.5
end subroutine
module kindmod
  integer, parameter :: wp = selected_real_kind(15)
  real(wp) :: cell
contains
  subroutine mod_add(x)
    real(wp), intent(out) :: x(2)
    x = 2
  end subroutine
end module
subroutine apply(fun, x)
  external fun
  real(kind=selected_real_kind(15)) :: fun
  real(kind=selected_real_kind(15)), intent(inout) :: x
  x = fun(x)
end subroutine
function cadd(x) result(y) bind(c)
  real(kind=selected_real_kind(15)), intent(in) :: x
  real(kind=selected_real_kind(15)) :: y
  !f2py intent(c) cadd
  y = x + 1
end function
subroutine mixvalued(n, x, y)
  integer, intent(in), value :: n
  real(kind=selected_real_kind(15)), intent(in) :: x
  real(kind=selected_real_kind(15)), intent(out) :: y
  y = x + n
end subroutine
