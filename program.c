#include<stdio.h>
struct REVA
{
    float fee;
    char name[25];
};
int main(){
    FILE*fptr1=fopen("REVA.txt","w+");
    struct REVA r;
    printf("\n Enter the fee:");
    scanf("%f",&r.fee);
    printf("\n Enter the uni name:\n");
    scanf("%s",r.name);
    fprintf(fptr1,"\n%.2f\t%s",r.fee,r.name);
    fclose(fptr1);
}