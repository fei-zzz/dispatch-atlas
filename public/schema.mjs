// Split schema fields without splitting alias annotations, lists or quoted defaults.
export function splitFields(text, separator=',') {
  let depth=0, quote='', start=0;const fields=[];
  for(let i=0;i<text.length;i++) {
    const c=text[i];
    if(quote) {if(c==='\\')i++;else if(c===quote)quote='';continue;}
    if(c==='"' || c==="'")quote=c;
    else if('([{'.includes(c))depth++;
    else if(')]}'.includes(c))depth--;
    else if(c===separator && depth===0){fields.push(text.slice(start,i).trim());start=i+1;}
  }
  fields.push(text.slice(start).trim());return fields.filter(Boolean);
}
export function parseSchema(schema) {
  const arrow=schema.lastIndexOf(' -> '),open=schema.indexOf('(');
  if(arrow<0 || open<0) return null;
  let keyword=false;
  const parameters=[];
  for(const field of splitFields(schema.slice(open+1,arrow).trim().slice(0,-1))) {
    if(field==='*'){keyword=true;continue;}
    const [declaration,...defaults]=splitFields(field,'=');
    const match=declaration.match(/^(.*)\s+([A-Za-z_][A-Za-z_0-9]*)$/);
    parameters.push({name:match?.[2] || declaration,type:match?.[1] || '—',default:defaults.length?defaults.join('='):null,keyword});
  }
  const result=schema.slice(arrow+4).trim();
  const returns=splitFields(result.startsWith('(')&&result.endsWith(')')?result.slice(1,-1):result);
  return {parameters,returns};
}
