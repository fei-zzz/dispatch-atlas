// Keep previously shared registration links working after the homepage move.
if(new URLSearchParams(location.hash.slice(1)).has('op')) location.replace('./operators.html'+location.hash);
