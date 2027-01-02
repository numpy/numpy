subroutine mapped(x)
  integer, parameter :: hp = selected_real_kind(15)
  real(hp), intent(out) :: x(2)
  x = 1
end subroutine
function mappedf(x)
  integer, parameter :: hp = selected_real_kind(15)
  real(hp) :: mappedf
  real(hp), intent(in) :: x
  mappedf = x
end function
