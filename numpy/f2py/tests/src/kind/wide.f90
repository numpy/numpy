subroutine wide(x)
  real(kind=selected_real_kind(16)), intent(out) :: x(2)
  x = 1
  x(2) = x(2) + epsilon(x(2))
end subroutine
