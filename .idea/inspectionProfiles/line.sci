function plotsin(v)
    x = 0:0.01:2*%pi
    y=sin(2*%pi*v*x)
    plot(x, y)
    title('sin parent func')
    endfunction
