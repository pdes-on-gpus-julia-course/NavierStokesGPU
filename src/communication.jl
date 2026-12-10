# communication.jl

# Helper macro, hide communication by preprocessing a piece of width block if hide is true,
# or don't hide if it's false
macro maybe_hide_communication(hide, bw, block)
    esc(:($hide ? (@hide_communication $bw $block) : $block))
end
