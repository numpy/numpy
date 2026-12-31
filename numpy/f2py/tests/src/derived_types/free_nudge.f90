subroutine nudge(p, s)
  use simple_derived, only : point
  implicit none
  type(point), intent(inout) :: p
  real(8), intent(in), value :: s
  p%x = p%x + s
end subroutine nudge

subroutine nudge_opt(p, s)
  use simple_derived, only : point
  implicit none
  type(point), optional, intent(inout) :: p
  real(8), intent(in) :: s
  if (present(p)) then
    p%x = p%x + s
  end if
end subroutine nudge_opt

real(8) function px(p)
  use simple_derived, only : point
  implicit none
  type(point), intent(in) :: p
  px = p%x
end function px
